#!/bin/bash
# Verify every image can import the model code it exists to run.
#
# Routing was validated before the first containerized demo run and all 9 arms
# did route correctly, but two images had been built with their entire pip
# section missing, which routing cannot see. The run reached a failing job 90
# minutes in. This is the gate that was absent.
set -uo pipefail
HERE="${MUTEME_CONTAINERS:-$(cd "$(dirname "$0")/.." && pwd)}"
APP="${MUTEME_APPTAINER_BIN:-/central/software9/spack/opt/spack/linux-rhel9-x86_64/gcc-13.2.0/apptainer-1.3.3-i5n6b74r3cbzfwmoulpqrv6ohvn6j2ml/bin/apptainer}"

fail=0
check() {
    local name="$1" mods="$2"
    local sif="$HERE/images/muteme-${name}_1.0.sif"
    if [ ! -f "$sif" ]; then
        echo "  MISSING  muteme-${name}_1.0.sif"
        fail=1
        return
    fi
    for mod in ${mods//,/ }; do
        if "$APP" exec "$sif" python -c "import $mod" > /dev/null 2>&1; then
            echo "  ok       $name :: $mod"
        else
            echo "  FAIL     $name :: import $mod"
            fail=1
        fi
    done
}

echo "=== image import check ($(date)) ==="
check esmc        "esm,torch,biotite"
check glm2        "torch,transformers"
check ligandmpnn  "torch,numpy,scipy"
check progen      "torch,transformers,tokenizers"
check tranception "torch,transformers,tokenizers,pandas"
check esm-msa-1b  "esm,torch,pandas"
check core        "pandas,numpy,torch,Bio,sklearn"
check rosetta     "pandas,numpy"

# The ProteinMPNN-ddG image is upstream and carries its own interpreter.
ddg="$HERE/images/proteinmpnn_ddg_1.0.0_base.sif"
if [ -f "$ddg" ]; then
    echo "  ok       proteinmpnn_ddg :: present ($(du -h "$ddg" | cut -f1))"
else
    echo "  MISSING  proteinmpnn_ddg_1.0.0_base.sif"
    fail=1
fi

if [ "$fail" -eq 0 ]; then
    echo "=== ALL IMAGES OK ==="
else
    echo "=== IMAGE CHECK FAILED ==="
fi
exit "$fail"
