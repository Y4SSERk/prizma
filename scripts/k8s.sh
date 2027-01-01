#!/usr/bin/env bash
# The app on a local Kubernetes (kind). Needs docker, terraform, kind and kubectl.
#   bash scripts/k8s.sh up       # cluster, secrets, images, manifests (mock LLM)
#   OVERLAY=base TF_VAR_llm_primary_key=... bash scripts/k8s.sh up    # real LLM
#   bash scripts/k8s.sh smoke    # MI test, upload, lesson, quiz, next level, class, erasure
#   bash scripts/k8s.sh down     # deletes the cluster and everything in it
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=prizma
NAMESPACE=prizma
OVERLAY=${OVERLAY:-ci}
IMAGES=(prizma/core:dev prizma/content:dev prizma/inference:dev prizma/caddy:dev)
kube() { kubectl --context "kind-$CLUSTER" --namespace "$NAMESPACE" "$@"; }
tf() { terraform -chdir=infra/terraform "$@"; }

case "${1:-}" in
up)
  for image in "${IMAGES[@]}"; do
    docker image inspect "$image" >/dev/null || { echo "missing $image: run make up first"; exit 1; }
  done
  tf init -input=false
  tf apply -input=false -auto-approve
  kind load docker-image --name "$CLUSTER" "${IMAGES[@]}"
  kube apply -k "infra/k8s/$OVERLAY"
  kube rollout status statefulset/postgres --timeout=180s
  for name in $(kube get deployments -o name); do
    kube rollout status "$name" --timeout=240s
  done
  ;;
smoke)
  mkdir -p secrets
  kube exec deploy/caddy -- cat //data/caddy/pki/authorities/local/root.crt > secrets/kind_root.crt
  uv run --no-sync python scripts/smoke.py --quick --url https://localhost:9443 \
    --ca secrets/kind_root.crt --timeout 180
  ;;
logs)
  kube get pods -o wide
  kube get events --sort-by=.lastTimestamp | tail -30
  for name in $(kube get deployments,statefulsets -o name); do
    echo "--- $name"
    kube logs "$name" --all-containers --tail=40 || true
  done
  ;;
down)
  tf destroy -input=false -auto-approve
  ;;
*)
  echo "usage: $0 up|smoke|logs|down" >&2
  exit 2
  ;;
esac
