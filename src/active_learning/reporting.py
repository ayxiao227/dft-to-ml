"""Figures and tables exclusively from saved predictions, selections and audit state."""
from collections import defaultdict
from contextlib import closing, contextmanager
import csv
import io
import json
from pathlib import Path
import tempfile
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw
from .config import canonical,hashed
from .costs import coverage
from .finalization import FINAL_EVALUATORS, checkpoint_key
from .saved_predictions import PREDICTION_FIELDS, saved_predictions
from .state import Store
from src.descriptors import input_features

COLORS={'random':'#737373','diversity':'#0072B2','uncertainty':'#D55E00',
        'uncertainty_diversity':'#009E73','uncertainty_random':'#CC79A7'}
REPORT_VERSION='saved_diagnostics_v3'


def _frame_bytes(frame):return frame.to_csv(index=False).encode()


def _savefig(fig,name,outputs):
    for extension in ['png','svg']:
        buffer=io.BytesIO();fig.savefig(buffer,format=extension,dpi=150,bbox_inches='tight',metadata={'Date':None} if extension=='svg' else None)
        outputs[name+'.'+extension]=buffer.getvalue()
    plt.close(fig)


def _draw_empty(axis,message):
    axis.text(.5,.5,message,ha='center',va='center',transform=axis.transAxes);axis.set_axis_off()


@contextmanager
def _prediction_workspace(s, checkpoints, metrics, finalized, evaluator):
    """Stage the detailed CSV and index latest diagnostic rows on disk."""
    latest = metrics.groupby(['repeat', 'strategy', 'partition', 'evaluator'])['round'].max().to_dict()
    with tempfile.TemporaryDirectory(prefix='.report.', dir=s.root) as directory:
        staged = Path(directory) / 'predictions.csv'
        with closing(sqlite3.connect(Path(directory) / 'diagnostics.sqlite3')) as db:
            db.execute('PRAGMA temp_store=FILE')
            db.execute('CREATE TABLE latest (repeat INTEGER, strategy TEXT, partition TEXT, evaluator TEXT, '
                       'observed REAL, predicted REAL, residual REAL, absolute REAL, uncertainty REAL, id TEXT, row TEXT)')
            db.execute('CREATE INDEX latest_group ON latest(partition,strategy,evaluator,repeat)')
            seen = False
            with staged.open('w', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=PREDICTION_FIELDS, lineterminator='\n')
                writer.writeheader()
                for row in saved_predictions(s, checkpoints, finalized):
                    seen = True
                    writer.writerow(row)
                    key = row['repeat'], row['strategy'], row['partition'], row['evaluator']
                    if row['evaluator'] in (evaluator, 'committee') and latest.get(key) == row['round']:
                        db.execute('INSERT INTO latest VALUES (?,?,?,?,?,?,?,?,?,?,?)', (*key,
                            row['observed_gap_ev'], row['predicted_gap_ev'], row['residual_ev'], row['absolute_error_ev'],
                            row['uncertainty_ev'], row['source_record_id'], canonical(row)))
            if not seen:
                raise ValueError('No saved predictions to report')
            yield staged, db


def _committee_diagnostics(db: sqlite3.Connection) -> tuple[list[dict], list[dict]]:
    """Reduce each sorted checkpoint to exact retention and disagreement summaries."""
    bins, retention = [], []
    groups = db.execute("SELECT partition,strategy,repeat,COUNT(*) FROM latest WHERE evaluator='committee' GROUP BY 1,2,3")
    for partition, strategy, repeat, count in groups:
        keys = {'partition': partition, 'strategy': strategy, 'repeat': repeat}
        fractions = [.1, .25, .5, .75, 1.]
        targets = [max(1, int(np.ceil(count * fraction))) for fraction in fractions]
        bin_count = min(5, count)
        width, extra = divmod(count, bin_count)
        widths = [width + int(index < extra) for index in range(bin_count)]
        rows = db.execute("SELECT uncertainty,absolute FROM latest WHERE evaluator='committee' AND partition=? AND strategy=? AND repeat=? ORDER BY uncertainty,id", (partition, strategy, repeat))
        total_error = bin_error = bin_uncertainty = 0.
        bin_index = bin_size = 0
        for seen, (uncertainty, error) in enumerate(rows, 1):
            total_error += error
            bin_error += error
            bin_uncertainty += uncertainty
            bin_size += 1
            for fraction, target in zip(fractions, targets):
                if seen == target:
                    retention.append({**keys, 'retained_fraction':fraction,'count':seen,'MAE_eV':total_error/seen})
            if bin_size == widths[bin_index]:
                bins.append({**keys, 'bin':bin_index,'count':bin_size,
                             'mean_uncertainty_ev':bin_uncertainty/bin_size,'MAE_eV':bin_error/bin_size})
                bin_index += 1
                bin_size = 0
                bin_error = bin_uncertainty = 0.
    return bins, retention


def _error_diagnostics(db: sqlite3.Connection, outputs: dict[str, bytes], evaluator: str) -> tuple[pd.DataFrame, list[dict]]:
    """Stream molecular subgroup totals and retain only bounded plot and worst rows."""
    subgroup_totals = defaultdict(lambda: [0, 0.])
    worst = []
    where = ' FROM latest WHERE evaluator=? AND partition=? AND strategy=?'
    groups = db.execute('SELECT partition,strategy,COUNT(*) FROM latest WHERE evaluator=? GROUP BY 1,2', (evaluator,))
    for partition, strategy, count in groups:
        keys = (evaluator, partition, strategy)
        # Keep the point visualizations bounded on large reports. Exact histogram
        # counts and molecular subgroup totals still use every saved observation.
        stride = max(1, (count + 19_999) // 20_000)
        point_query = 'SELECT observed,predicted,residual,ROW_NUMBER() OVER (ORDER BY rowid) AS position' + where
        points = list(db.execute(f'SELECT observed,predicted,residual FROM ({point_query}) WHERE (position-1) % ? = 0',
                                 (*keys, stride)))
        start, end, rmin, rmax, amin, amax = db.execute(
            'SELECT MIN(MIN(observed,predicted)),MAX(MAX(observed,predicted)),MIN(residual),MAX(residual),MIN(absolute),MAX(absolute)' + where, keys).fetchone()
        bin_count = min(25, max(3, count // 3))
        residual_edges = np.histogram_bin_edges([rmin, rmax], bins=bin_count)
        absolute_edges = np.histogram_bin_edges([amin, amax], bins=bin_count)
        residual_counts = np.zeros(bin_count, dtype=np.int64)
        absolute_counts = np.zeros(bin_count, dtype=np.int64)
        records = db.execute('SELECT repeat,absolute,residual,row' + where, keys)
        while chunk := records.fetchmany(4096):
            residual_counts += np.histogram([row[2] for row in chunk], bins=residual_edges)[0]
            absolute_counts += np.histogram([row[1] for row in chunk], bins=absolute_edges)[0]
            for repeat, error, _, saved in chunk:
                f, mol = input_features(json.loads(saved)['input_smiles'])
                cyclic = mol.GetRingInfo().NumRings() > 0
                tags = ['all', 'cyclic' if cyclic else 'acyclic', 'heavy_atoms_' + str(mol.GetNumHeavyAtoms()),
                        'elements_' + ','.join(sorted({atom.GetSymbol() for atom in mol.GetAtoms()}))]
                tags.extend(name for name in ['n_nitroso','n_amine_noxide','n_carbonyl','n_conj_carbonyl_v2','n_azo'] if f[name] > 0)
                for tag in tags:
                    totals = subgroup_totals[partition, strategy, repeat, tag]
                    totals[0] += 1
                    totals[1] += error
        worst.extend(json.loads(row[0]) for row in db.execute('SELECT row' + where + ' ORDER BY absolute DESC,id LIMIT 12', keys))
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        observed, predicted, residual = np.asarray(points).T
        plot = axes[0, 0]
        if count > 2000:
            plot.hexbin(observed, predicted, gridsize=40, mincnt=1)
        else:
            plot.scatter(observed, predicted, s=13, alpha=.6, color=COLORS[strategy])
        pad = max((end - start) * .05, .05)
        plot.plot([start-pad,end+pad],[start-pad,end+pad],'k--',linewidth=.8)
        plot.set(xlim=(start-pad,end+pad),ylim=(start-pad,end+pad),xlabel='Observed gap (eV)',ylabel='Predicted gap (eV)')
        plot.set_aspect('equal',adjustable='box')
        axes[0,1].scatter(predicted,residual,s=13,alpha=.6,color=COLORS[strategy]);axes[0,1].axhline(0,color='black',linewidth=.8)
        axes[0,1].set(xlabel='Predicted gap (eV)',ylabel='Predicted − observed (eV)')
        for axis, counts, edges, label in [(axes[1,0],residual_counts,residual_edges,'Residual (eV)'),
                                           (axes[1,1],absolute_counts,absolute_edges,'Absolute error (eV)')]:
            axis.bar(edges[:-1], counts, width=np.diff(edges), align='edge', color=COLORS[strategy])
            axis.set(xlabel=label,ylabel='Count')
        fig.suptitle(f'{partition}: {strategy}, {evaluator}, latest checkpoints (repeats may share molecules)')
        fig.tight_layout();_savefig(fig,f'{partition}_{strategy}_errors',outputs)
    subgroups = pd.DataFrame([
        {'partition':partition,'strategy':strategy,'repeat':repeat,'evaluator':evaluator,'subgroup':tag,
         'count':count,'MAE_eV':error/count}
        for (partition,strategy,repeat,tag),(count,error) in sorted(subgroup_totals.items())])
    return subgroups, worst


def report(s: Store, failpoint: str | None = None, *, evaluator: str = 'rf') -> dict:
    """Render saved errors for the chosen evaluator and retain committee disagreement."""
    if evaluator not in FINAL_EVALUATORS:
        raise ValueError(f'Unknown diagnostic evaluator: {evaluator}')
    plt.rcParams.update({'font.size':10,'svg.hashsalt':'dft-to-ml-active-learning-v1'})
    config=s.meta('config');checkpoints=s.rows('SELECT * FROM checkpoints ORDER BY repeat,strategy,round')
    finalized = s.meta('finalization', {}).get('status') == 'completed'
    outputs={};m=[]
    by_checkpoint = {checkpoint_key(cp): cp for cp in checkpoints}
    for row in s.rows("SELECT * FROM metrics WHERE partition='validation' OR (? AND partition='final') ORDER BY repeat,strategy,round,evaluator,partition", (finalized,)):
        cp = by_checkpoint[checkpoint_key(row)]
        data=json.loads(cp['metadata']);attempts=s.rows('SELECT * FROM attempts WHERE repeat=? AND strategy=? AND round<=?',(row['repeat'],row['strategy'],row['round']))
        cost=coverage(attempts)
        m.append({**{k:v for k,v in row.items() if k!='data'},**json.loads(row['data']),
                  'label_count':data['label_count'],'attempt_count':data['attempt_count'],
                  'allocated_cpu_hours':cost['allocated_cpu_hours']['measured_sum'] if cost['allocated_cpu_hours']['complete'] else None,
                  'cost_known_attempts':cost['allocated_cpu_hours']['known_attempts'],
                  'cost_total_attempts':cost['allocated_cpu_hours']['total_attempts'],
                  'evaluator_seconds':data['evaluator_seconds'],'committee_seconds':data['committee_seconds'],'prediction_seconds':data['prediction_seconds']})
    if not m:
        raise ValueError('No saved metrics to report')
    metrics=pd.DataFrame(m);outputs['metrics.csv']=_frame_bytes(metrics)
    attempts=pd.DataFrame(s.rows('SELECT * FROM attempts ORDER BY repeat,strategy,round,id,attempt'))
    # Final heldout label evidence is never exposed in a development report.
    if not finalized:
        attempts=attempts.drop(columns=['evidence','log_hash'],errors='ignore')
    outputs['attempts.csv']=_frame_bytes(attempts)
    selections=pd.DataFrame([{**r,**json.loads(r['detail'])} for r in s.rows('SELECT * FROM selections ORDER BY repeat,strategy,round,id')])
    outputs['selections.csv']=_frame_bytes(selections.drop(columns=['detail'],errors='ignore'))
    curation, _ = s.verified_artifact('curation.json', 'attrition')
    outputs['attrition.csv']=_frame_bytes(pd.DataFrame(json.loads(curation.read_text())))
    outputs['rounds.csv']=_frame_bytes(pd.DataFrame([{**r,**json.loads(r['metadata'])} for r in s.rows('SELECT * FROM rounds ORDER BY repeat,strategy,round')]))
    outputs['cost_coverage.json']=canonical(coverage(s.rows('SELECT * FROM attempts'))).encode()
    summaries=[];paired=[];threshold=[]
    for axis in ['label_count','attempt_count','allocated_cpu_hours']:
        current=metrics.dropna(subset=[axis]).sort_values('round').drop_duplicates(['repeat','strategy','partition','evaluator',axis],keep='last')
        if not current.empty:
            grouped=current.groupby(['partition','evaluator','strategy',axis],dropna=False)['MAE_eV'].agg(['mean','std','count']).reset_index()
            grouped['axis']=axis;grouped=grouped.rename(columns={axis:'budget'});summaries.extend(grouped.to_dict('records'))
            baseline=current[current.strategy=='random']
            for strategy in config['acquisition']['strategies']:
                if strategy=='random':continue
                other=current[current.strategy==strategy]
                joined=other.merge(baseline,on=['repeat','partition','evaluator',axis],suffixes=('','_random'))
                for _,row in joined.iterrows():paired.append({'repeat':int(row['repeat']),'partition':row['partition'],'evaluator':row['evaluator'],
                    'strategy':strategy,'axis':axis,'budget':row[axis],'delta_MAE_eV':row['MAE_eV']-row['MAE_eV_random']})
    outputs['learning_summary.csv']=_frame_bytes(pd.DataFrame(summaries));outputs['paired_differences.csv']=_frame_bytes(pd.DataFrame(paired))
    if config['target_mae_ev'] is not None:
        for keys,group in metrics[metrics.partition=='validation'].groupby(['repeat','strategy','evaluator']):
            reached=group.sort_values('round');reached=reached[reached.MAE_eV<=config['target_mae_ev']]
            threshold.append({'repeat':keys[0],'strategy':keys[1],'evaluator':keys[2],
                'threshold_eV':config['target_mae_ev'],'status':'first observed checkpoint' if len(reached) else 'not reached',
                'label_count':int(reached.iloc[0].label_count) if len(reached) else None,
                'attempt_count':int(reached.iloc[0].attempt_count) if len(reached) else None})
    outputs['threshold.csv']=_frame_bytes(pd.DataFrame(threshold))
    partitions=sorted(metrics.partition.unique());evaluators=['mean','ridge','rf','committee']
    for partition in partitions:
        for axis,title in [('label_count','Training labels (including initial)'),('attempt_count','Attempted calculations'),('allocated_cpu_hours','Measured allocated CPU-hours (complete coverage only)')]:
            fig,axes=plt.subplots(2,2,figsize=(11,8),squeeze=False)
            for curve_evaluator,ax in zip(evaluators,axes.flat):
                subset=metrics[(metrics.partition==partition)&(metrics.evaluator==curve_evaluator)].dropna(subset=[axis]).sort_values('round').drop_duplicates(['repeat','strategy',axis],keep='last')
                if subset.empty:_draw_empty(ax,'No complete measured cost' if axis=='allocated_cpu_hours' else 'No saved predictions');continue
                for strategy in config['acquisition']['strategies']:
                    data=subset[subset.strategy==strategy].groupby(axis)['MAE_eV'].agg(['mean','std']).reset_index().sort_values(axis)
                    if data.empty:continue
                    color=COLORS[strategy];ax.plot(data[axis],data['mean'],marker='o',color=color,label=strategy)
                    if data['std'].notna().any():ax.fill_between(data[axis],data['mean']-data['std'].fillna(0),data['mean']+data['std'].fillna(0),color=color,alpha=.15)
                    for _,rep in subset[subset.strategy==strategy].groupby('repeat'):ax.plot(rep[axis],rep.MAE_eV,color=color,alpha=.25,linewidth=.6)
                ax.set(title=curve_evaluator,xlabel=title,ylabel='MAE (eV)');ax.legend(fontsize=7)
            fig.suptitle(f'{partition}: mean ± sample SD across seeded repeats; individual runs faint')
            fig.tight_layout();_savefig(fig,f'{partition}_learning_{axis}',outputs)
    with _prediction_workspace(s, checkpoints, metrics, finalized, evaluator) as (staged, diagnostics_db):
        diagnostics, selective = _committee_diagnostics(diagnostics_db)
        subgroups, worst = _error_diagnostics(diagnostics_db, outputs, evaluator)
        return _publish_report(s, config, checkpoints, selections, partitions, paired, outputs,
                               diagnostics, selective, subgroups, worst, staged, failpoint, evaluator)


def _publish_report(s, config, checkpoints, selections, partitions, paired, outputs,
                    diagnostics, selective, subgroups, worst, staged, failpoint, evaluator):
    chemistry = []
    outputs['uncertainty_bins.csv']=_frame_bytes(pd.DataFrame(diagnostics));outputs['selective_prediction.csv']=_frame_bytes(pd.DataFrame(selective))
    for partition in partitions:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for strategy in config['acquisition']['strategies']:
            d=pd.DataFrame(diagnostics);d=d[(d.partition==partition)&(d.strategy==strategy)]
            if not d.empty:axes[0].scatter(d.mean_uncertainty_ev,d.MAE_eV,s=20,label=strategy,color=COLORS[strategy])
            d=pd.DataFrame(selective);d=d[(d.partition==partition)&(d.strategy==strategy)]
            if not d.empty:
                d=d.groupby('retained_fraction').MAE_eV.mean();axes[1].plot(d.index,d.values,label=strategy,color=COLORS[strategy])
        axes[0].set(xlabel='Mean committee disagreement (eV)',ylabel='Committee bin MAE (eV)')
        axes[1].set(xlabel='Retained fraction (least uncertain first)',ylabel='Selective committee MAE (eV)');axes[1].legend(fontsize=7)
        fig.suptitle(f'{partition}: committee disagreement and error ranking');fig.tight_layout();_savefig(fig,f'{partition}_uncertainty',outputs)
    outputs['subgroups.csv']=_frame_bytes(subgroups);outputs['worst_predictions.csv']=_frame_bytes(pd.DataFrame(worst))
    if worst:
        unique={r['source_record_id']:r for r in sorted(worst,key=lambda r:-r['absolute_error_ev'])};depicted=list(unique.values())[:12]
        grid=Draw.MolsToGridImage([Chem.MolFromSmiles(r['input_smiles']) for r in depicted],molsPerRow=4,subImgSize=(240,180),legends=[r['source_record_id'][:14] for r in depicted],useSVG=True)
        outputs['worst_molecules.svg']=str(grid).encode()
    molecular={r['id']:json.loads(r['record']) for r in s.rows('SELECT * FROM molecules')}
    selection_diversity=[]
    from .experiment import read_features
    from .acquisition import distances
    features=read_features(s)
    batch_references={}
    for _,row in selections.sort_values(['repeat','strategy','round','selection_order']).iterrows() if not selections.empty else []:
        molrow=molecular[row['id']];f,mol=input_features(molrow['input_smiles'])
        chemistry.append({'repeat':row['repeat'],'strategy':row['strategy'],'round':row['round'],'source_record_id':row['id'],**{k:f[k] for k in ['HeavyAtomCount','n_nitroso','n_amine_noxide','n_carbonyl','n_conj_carbonyl_v2']}})
        batch=(int(row['repeat']),row['strategy'],int(row['round']))
        if batch not in batch_references:
            batch_references[batch]=[r['id'] for r in s.rows("SELECT id FROM attempts WHERE repeat=? AND strategy=? AND round<? AND status='accepted' ORDER BY id",batch)]
        refs=batch_references[batch]
        fp=features.rows([row['id']],True)[0]
        diversity=min((float(distances(features.rows([ref],True),fp,config['acquisition']['chunk_size'])[0]) for ref in refs),default=1.)
        selection_diversity.append({'repeat':row['repeat'],'strategy':row['strategy'],'round':row['round'],'diversity_distance':diversity,'uncertainty_ev':row.get('uncertainty_ev')})
        refs.append(row['id'])
    outputs['selected_chemistry.csv']=_frame_bytes(pd.DataFrame(chemistry));outputs['selected_diversity.csv']=_frame_bytes(pd.DataFrame(selection_diversity))
    if selection_diversity:
        d=pd.DataFrame(selection_diversity)
        fig,ax=plt.subplots(figsize=(8,4))
        for strategy,group in d.groupby('strategy'):
            summary=group.groupby('round').diversity_distance.mean()
            ax.plot(summary.index,summary.values,marker='o',label=strategy,color=COLORS[strategy])
        ax.set(xlabel='Acquisition round',ylabel='Mean input-fingerprint minimum distance at selection');ax.legend(fontsize=7)
        fig.tight_layout();_savefig(fig,'selected_diversity',outputs)
    if chemistry:
        comp=pd.DataFrame(chemistry).groupby('strategy')[['n_nitroso','n_amine_noxide','n_carbonyl','n_conj_carbonyl_v2']].mean()
        fig,ax=plt.subplots(figsize=(9,4));comp.plot.bar(ax=ax);ax.set(ylabel='Mean count per selected molecule',xlabel='Strategy');fig.tight_layout();_savefig(fig,'selected_composition',outputs)
    # Paired individual differences; no assertion of independent datasets or significance.
    if paired:
        differences=pd.DataFrame(paired);fig,ax=plt.subplots(figsize=(8,4))
        for strategy in config['acquisition']['strategies']:
            d=differences[(differences.axis=='label_count')&(differences.evaluator==evaluator)&(differences.partition=='validation')&(differences.strategy==strategy)]
            if not d.empty:ax.scatter(d.budget,d.delta_MAE_eV,label=strategy,color=COLORS[strategy],alpha=.6)
        ax.axhline(0,color='black',linewidth=.8);ax.set(xlabel='Matched training labels',ylabel='Paired MAE − random MAE (eV)',
                                                      title=f'Paired validation errors for {evaluator}')
        ax.legend(fontsize=8);fig.tight_layout();_savefig(fig,'paired_differences',outputs)
    cost=coverage(s.rows('SELECT * FROM attempts'));sizes=[p['sizes'] for p in s.meta('partitions')]
    text=f'''# DFT orbital-gap active learning\n\nQuestion: can acquisition reduce labels or measured calculation cost needed to predict orbital gaps (eV), especially on unfamiliar structures?\n\nDataset: {config['dataset']}; source SHA-256 `{config['source']['sha256']}`. Cohort: {s.meta('attrition')}. Split: {config['split']['mode']} / {config['split']['policy']}. Achieved sizes by repeat: `{canonical(sizes)}`.\n\nInitial labels count toward the training budget. Validation/final labels are fixed additional overhead; tuning pilot labels: 0. Evaluators: mean, training-scaled Ridge, RF and molecule-bootstrap RF committee. Fixed settings; input-only 2D features; disagreement is sample SD in eV. Capped acquisition: {config['acquisition']['candidate_cap'] is not None}.\n\nFinalization: {s.meta('finalization',{}).get('status','not finalized')}. Final errors are present only after explicit finalization.\n\nFigures use consistent strategy colors, individual seeded repeats and mean ± sample SD (ddof=1). This is conditional variability across seeded runs; repeats may share molecules and are not independent datasets. Tiny synthetic smoke runs provide software acceptance evidence, not AL superiority. The group policy is a topology heuristic, not guaranteed distribution shift. Retrospective budgets simulate requested labels, not measured DFT savings. No monotonic curve, interpolation or threshold advantage is assumed.\n\nMeasured cost coverage: `{canonical(cost)}`. Unknown costs remain null; only complete-cost checkpoints enter cost curves. Allocated CPU-hours differ from consumed CPU seconds. Acquisition and model overhead are in saved tables; diagnostic committees on random/diversity count as overhead. Failed and retried attempts remain visible.\n\nUncertainty plots test error ranking, not calibrated intervals. Subgroups use input graph counts/chemistry and include sample counts. Missing subgroup cells are absent, not zero-error. Worst predictions include short-ID depictions and full SMILES in tables. For plots with more than 20,000 latest RF rows, point plots use a fixed stride. Error histograms and summary tables use every row.\n\nAt duplicate label/attempt/cost budgets within a repeat, paired and aggregate curves use the latest recorded checkpoint; raw per-round metrics remain saved. All plots/tables are generated from saved artifacts without fitting. Consult `metrics.csv`, `learning_summary.csv`, `paired_differences.csv`, `threshold.csv`, `attempts.csv`, `cost_coverage.json`, `attrition.csv`, `selected_chemistry.csv`, `subgroups.csv` and `worst_predictions.csv`. Round reservations, candidate hashes/caps, degeneracy warnings, seeds and acquisition elapsed seconds are in `rounds.csv`. No scientific superiority or complete-cost claim is made by this report.\n\n![Validation learning](validation_learning_label_count.png)\n\n![Paired differences](paired_differences.png)\n\n![Uncertainty](validation_uncertainty.png)\n'''
    text = text.replace('# DFT orbital-gap active learning\n', f'# DFT orbital-gap active learning\n\nDiagnostic evaluator `{evaluator}`.\n')
    text = text.replace('20,000 latest RF rows', '20,000 latest diagnostic evaluator rows')
    if 'paired_differences.png' not in outputs:text=text.replace('![Paired differences](paired_differences.png)','No paired random comparison is available for this configuration.')
    outputs['report.md']=text.encode()
    final = s.meta('finalization', {})
    report_final = final if final.get('status') == 'completed' else final.get('status')
    inputs=hashed([REPORT_VERSION,evaluator,s.meta('config_hash'),[cp['predictions'] for cp in checkpoints],report_final,s.rows('SELECT * FROM attempts')])
    relative='reports/'+inputs[:16]
    with s.transaction(failpoint):
        s.publish_staged(relative+'/predictions.csv', staged, 'report', failpoint)
        for name,content in outputs.items():s.artifact(relative+'/'+name,content,'report',failpoint)
    return {'report':str(s.root/relative/'report.md'),'tables_and_figures':len(outputs)+1,
            'version':REPORT_VERSION,'evaluator':evaluator}
