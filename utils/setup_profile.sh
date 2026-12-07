#!/bin/bash
# -----------------------------------------------------------------------------
# Create a PostgreSQL database + AiiDA profile for aiida-gw (run on the machine with AiiDA).
#
# Usage:
#   DB_PASS=... bash utils/setup_profile.sh [PROFILE_NAME]      # default profile name: gw2d_cp2k
#
# Settings can be overridden with environment variables:
#   DB_USER (default: $USER), DB_PASS (prompted if unset), DB_HOST (localhost), DB_PORT (5432),
#   REPO_ROOT (default: $AIIDA_PATH or ~/.aiida-repos), AIIDA_EMAIL, AIIDA_FIRST_NAME,
#   AIIDA_LAST_NAME, AIIDA_INSTITUTION
#
# Requires PostgreSQL (createdb needs `sudo -u postgres`), RabbitMQ and verdi in PATH.
# Existing profiles are never modified. Afterwards: bash utils/setup_cluster.sh otus|rosi
# -----------------------------------------------------------------------------
set -euo pipefail

PROFILE_NAME="${1:-gw2d_cp2k}"
DB_USER="${DB_USER:-$USER}"
DB_HOST="${DB_HOST:-localhost}"
DB_PORT="${DB_PORT:-5432}"
DB_NAME="db_${PROFILE_NAME}"
REPO_ROOT="${REPO_ROOT:-${AIIDA_PATH:-$HOME/.aiida-repos}}"
REPO_DIR="${REPO_ROOT}/repo_${PROFILE_NAME}"
AIIDA_EMAIL="${AIIDA_EMAIL:-h.tahmasb@gmail.com}"
AIIDA_FIRST_NAME="${AIIDA_FIRST_NAME:-Hossein}"
AIIDA_LAST_NAME="${AIIDA_LAST_NAME:-Tahmasbi}"
AIIDA_INSTITUTION="${AIIDA_INSTITUTION:-CASUS}"

if [ -z "${DB_PASS:-}" ]; then
    read -r -s -p "PostgreSQL password for role '${DB_USER}': " DB_PASS
    echo
fi

command -v verdi >/dev/null || { echo "ERROR: verdi not found (activate the aiida environment)"; exit 1; }
command -v psql >/dev/null || { echo "ERROR: psql not found (install/start PostgreSQL)"; exit 1; }

if verdi profile show "${PROFILE_NAME}" &>/dev/null; then
    echo "Profile '${PROFILE_NAME}' already exists; nothing to do."
    exit 1
fi

echo "=== 1. PostgreSQL role and database '${DB_NAME}' (owner ${DB_USER}) ==="
sudo -u postgres psql -tc "SELECT 1 FROM pg_roles WHERE rolname = '${DB_USER}'" | grep -q 1 \
    || sudo -u postgres createuser "${DB_USER}"
sudo -u postgres psql -tc "SELECT 1 FROM pg_database WHERE datname = '${DB_NAME}'" | grep -q 1 \
    && echo "  database exists" \
    || sudo -u postgres createdb -O "${DB_USER}" "${DB_NAME}"
sudo -u postgres psql -q -c "ALTER ROLE \"${DB_USER}\" WITH PASSWORD '${DB_PASS}'"
sudo -u postgres psql -q -d "${DB_NAME}" -c "GRANT USAGE, CREATE ON SCHEMA public TO \"${DB_USER}\""

echo "=== 2. AiiDA profile '${PROFILE_NAME}' (repository ${REPO_DIR}) ==="
mkdir -p "${REPO_DIR}"
verdi profile setup core.psql_dos --non-interactive \
    --profile-name "${PROFILE_NAME}" \
    --first-name "${AIIDA_FIRST_NAME}" --last-name "${AIIDA_LAST_NAME}" \
    --email "${AIIDA_EMAIL}" --institution "${AIIDA_INSTITUTION}" \
    --database-hostname "${DB_HOST}" --database-port "${DB_PORT}" \
    --database-name "${DB_NAME}" --database-username "${DB_USER}" --database-password "${DB_PASS}" \
    --repository-uri "file://${REPO_DIR}" \
    --use-rabbitmq --set-as-default

# RabbitMQ >= 3.8.15 needs a large consumer_timeout for long GW jobs (set in
# /etc/rabbitmq/advanced.config); with that in place the version warning can be silenced:
verdi -p "${PROFILE_NAME}" config set warnings.rabbitmq_version False

verdi -p "${PROFILE_NAME}" status
echo
echo "Done. Set 'aiida_profile = \"${PROFILE_NAME}\"' in config.toml, then:"
echo "  bash utils/setup_cluster.sh otus     # and/or rosi"
