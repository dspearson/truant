# Sourced by the scripts of this directory. Sets:
#   MAIN   the main checkout of the repository (also when the script is in a work tree)
#   AUDIT  the working directory of the audit: $TRUANT_AUDIT_DIR, or .local/audit in the
#          main checkout (git-ignored). Work trees rv-NAME, results and scratch files live
#          there; build output goes to target/audit-NAME of the main checkout.
here=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
MAIN=$(dirname "$(git -C "$here" rev-parse --path-format=absolute --git-common-dir)")
AUDIT="${TRUANT_AUDIT_DIR:-$MAIN/.local/audit}"
