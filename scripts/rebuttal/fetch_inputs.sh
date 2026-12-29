#!/usr/bin/env bash
# Download the third-party inputs of the SIMPLER, RoboLab and PolaRiS retrospectives
# (Appendix J and the RoboLab / PolaRiS sentences of Appendices I and N).
# They are not redistributed here.  Each file is checked against the SHA-256 we used.
#
#   bash scripts/rebuttal/fetch_inputs.sh
#
# Writes runs/rebuttal-2026-11/simpler/in/ and runs/rebuttal-2026-11/robolab_polaris/in/.
set -euo pipefail
cd "$(dirname "$0")/../.."
S=runs/rebuttal-2026-11/simpler/in
R=runs/rebuttal-2026-11/robolab_polaris/in
mkdir -p "$S" "$R/robolab_src" "$R/polaris_src"

get() {  # url dest sha256
  [ -f "$2" ] || curl -fsSL "$1" -o "$2"
  echo "$3  $2" | sha256sum -c -
}

# SIMPLER (MIT): the released REAL_PERF and SIMPLER_PERF tables
get https://raw.githubusercontent.com/simpler-env/SimplerEnv/main/simpler_env/utils/metrics.py \
    "$S/metrics.py" ee8596be6997d41295bf5b25f90c9b5b3ba47ef2bd92296b8c45e7ffc5606dc6

# RoboLab (arXiv 2604.09860v4) and PolaRiS (arXiv 2512.16881v2): PDFs and LaTeX sources
get https://arxiv.org/pdf/2604.09860v4 "$R/robolab_2604.09860v4.pdf" \
    49da5e317e36c4320eb3896cfca4ea1600908f8ed591a1e643ff65c405fba73e
get https://arxiv.org/pdf/2512.16881v2 "$R/polaris_2512.16881v2.pdf" \
    0db552e4ba53e68a3070314df2124ac7a63074f50d4acd425e35feb33dd64a46
[ -f "$R/robolab_2604.09860v4.src" ] || curl -fsSL https://arxiv.org/e-print/2604.09860v4 -o "$R/robolab_2604.09860v4.src"
[ -f "$R/polaris_2512.16881v2.src" ] || curl -fsSL https://arxiv.org/e-print/2512.16881v2 -o "$R/polaris_2512.16881v2.src"
tar -xzf "$R/robolab_2604.09860v4.src" -C "$R/robolab_src"
tar -xzf "$R/polaris_2512.16881v2.src" -C "$R/polaris_src"
sha256sum -c - <<EOF
0123ba51f77471c247c04f8ad3558e46b43e7ddd4ae9ff3480c2fbce1a036a53  $R/robolab_src/imgs/policy_scores_correlation.png
3a4dfb0a13d1c85800ec497b8ea349bee5e61e721602ddf856aac39ce96bf426  $R/robolab_src/table_overall.tex
03102ec0933084dd1ade3fa7ea035dac83262ca165e472544c6e051838708b57  $R/polaris_src/figures/roboarena_correlation.png
EOF
echo "inputs ready"
