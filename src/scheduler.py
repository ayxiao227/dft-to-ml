"""SLURM rendering, independent of molecular geometry generation."""
import re
from pathlib import Path
from src.schema import safe_component

def create_txt_file(molecule_name, output_dir, ID, son=False, user=None,
                    dft_folder="dft_ml", account=None,
                    scratch_dir=None, memory="10G",
                    time="02-00:00", cpus=12):
    """Fail closed and retain scratch whenever execution or transfer fails."""
    import shlex
    for value in (molecule_name, ID, user, dft_folder, account):
        if value is not None:
            safe_component(value)
    if not re.fullmatch(r"[1-9][0-9]*[GMgm]", memory):
        raise ValueError("SLURM memory must be a positive integer with G or M suffix")
    if not re.fullmatch(r"[0-9:-]+", time) or not isinstance(cpus, int) or cpus < 1:
        raise ValueError("Invalid runtime or CPU count")
    if scratch_dir is not None and not Path(scratch_dir).is_absolute():
        raise ValueError("scratch_dir must be absolute")
    home = f"/home/{user}" if user else "${HOME:?}"
    base = f"{home}/{dft_folder}"
    source = f"{base}/gjf_files/{ID}/{molecule_name}.gjf"
    destination = f"{base}/log_files/{ID}"
    account_line = f"#SBATCH --account={account}\n" if account else ""
    quote = shlex.quote
    if scratch_dir is None:
        scratch = '"${DFT_SCRATCH:-${SLURM_TMPDIR:-${TMPDIR:?Set DFT_SCRATCH to an absolute scratch path}}}"'
    else:
        scratch = quote(str(Path(scratch_dir) / user if user else Path(scratch_dir)))
    script = f"""#!/bin/bash
#SBATCH --job-name={molecule_name}
#SBATCH --nodes=1
#SBATCH --mem={memory}
#SBATCH --time={time}
#SBATCH --cpus-per-task={cpus}
{account_line}set -euo pipefail
scratch_root={scratch}
[[ "$scratch_root" == /* ]] || {{ echo "Scratch path must be absolute" >&2; exit 1; }}
mkdir -p "$scratch_root"
work=$(mktemp -d "$scratch_root/${{SLURM_JOB_ID:?}}.XXXXXX")
trap 'echo "Job failed; retained scratch: $work" >&2' ERR
cd "$work"
cp -- "{source}" input.gjf
# Inherit the Gaussian environment configured before submission.
g16 input.gjf
# Gaussian can leave an error log even if a wrapper reports success.
grep -q 'Normal termination of Gaussian' input.log
if grep -q 'Error termination' input.log; then exit 1; fi
formchk {quote(molecule_name + '.chk')} output.fchk
mkdir -p "{destination}"
# Each job gets its own output directory; reruns never overwrite prior results.
result_dir="{destination}"/"${{SLURM_JOB_ID}}"
mkdir "$result_dir"
cp -- input.gjf "$result_dir/{molecule_name}.gjf"
cp -- input.log "$result_dir/{molecule_name}.log"
cp -- {quote(molecule_name + '.chk')} "$result_dir/{molecule_name}.chk"
cp -- output.fchk "$result_dir/{molecule_name}.fchk"
rm -rf -- "$work"
"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{molecule_name}.txt"
    path.write_text(script)
    return path


