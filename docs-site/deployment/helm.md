# Helm Chart

*Added in v3.11.0; the chart's server contract was fixed after v3.21.0*

Deploy Director-AI to Kubernetes with the bundled Helm chart at `deploy/helm/director-ai/`.

## Install

```bash
kubectl create secret generic director-secrets \
  --from-literal=api-keys=your-secret-key

helm install director-ai deploy/helm/director-ai/ \
  --set server.profile=thorough \
  --set server.secret=director-secrets
```

The keys in `DIRECTOR_API_KEYS` are enforced whatever the profile: `serve --profile`
applies every `DIRECTOR_*` variable of the environment over the profile.

The container runs `serve --host 0.0.0.0 --port <server.port> --workers <server.workers>
--profile <server.profile>`, plus `--production` when `server.production` is true. The
image tag defaults to the chart's `appVersion`, which the release keeps equal to the
package version.

## Configuration

Key values in `values.yaml`:

| Value | Default | Description |
|-------|---------|-------------|
| `replicaCount` | `1` | Number of replicas (ignored when autoscaling is on) |
| `image.repository` | `ghcr.io/anulum/director-ai` | Container image |
| `image.tag` | `""` | Image tag; empty means the chart's `appVersion` |
| `server.port` | `8080` | Port `serve` listens on, and the container port |
| `server.workers` | `2` | Uvicorn workers (`serve --workers`) |
| `server.profile` | `fast` | Profile (`serve --profile`): fast, thorough, medical, … |
| `server.production` | `false` | Start with `--production`; needs the production variables (below) |
| `server.secret` | `""` | One Secret holding the server's secret variables |
| `server.secretKeys` | `DIRECTOR_API_KEYS: api-keys`, the others empty | Each variable's key in that Secret; an empty key leaves the variable out |
| `server.extraEnv` | `[]` | Further container environment variables |
| `probes.liveness`, `probes.readiness` | see `values.yaml` | Probe timing |
| `gpu.enabled` | `false` | Add `gpu.resources.limits` to the CPU and memory limits |
| `writableVolumes` | `/tmp`, `/home/appuser/.cache`, `/app/director-models`, `/app/audit`, `/app/chroma` | Writable mounts for the read-only root: emptyDir, or the PersistentVolumeClaim `existingClaim` names |
| `rollout.maxUnavailable` / `rollout.maxSurge` | `0` / `1` | Rolling update that never removes a ready pod first |
| `rollout.preStopSleepSeconds` | `5` | Drain time before the container is stopped |
| `podDisruptionBudget.enabled` | `false` | Render a PodDisruptionBudget (`minAvailable`) |
| `autoscaling.enabled` | `false` | Render a HorizontalPodAutoscaler on CPU |
| `ingress.enabled` | `false` | Render an Ingress to the `http` port |

## GPU Mode

```bash
helm install director-ai deploy/helm/director-ai/ \
  --set gpu.enabled=true \
  --set server.profile=thorough
```

The GPU limit is added to `resources.limits`; the CPU and memory limits stay.

## Production

```bash
helm install director-ai deploy/helm/director-ai/ \
  --set server.production=true \
  --set server.profile=production \
  --set server.secret=director-secrets \
  --set server.secretKeys.DIRECTOR_API_KEY_TENANT_MAP=api-key-tenant-map \
  --set server.secretKeys.DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS=knowledge-write-hmac-keys \
  --set server.secretKeys.DIRECTOR_AUDIT_SALT=audit-salt \
  --set server.secretKeys.DIRECTOR_AUDIT_HMAC_SECRET=audit-hmac-secret \
  --set writableVolumes.audit.existingClaim=director-audit
```

Production refuses to start without API keys, knowledge-write HMAC keys, an audit salt and
an audit HMAC secret, and the production profile, which routes by tenant, also needs the
key-to-tenant map. The chart refuses to render `server.production=true` unless each of
these variables comes from `server.secret` through `server.secretKeys`, or from
`server.extraEnv`. The production profile writes its audit log and its compliance,
feedback and stats databases under `/app/audit`; give that volume a PersistentVolumeClaim,
or the audit trail is lost with the pod.

## Security

The chart enforces:

- `runAsNonRoot: true` (UID 1000)
- `readOnlyRootFilesystem: true`, with emptyDir volumes for every path the server writes
- All capabilities dropped
- `allowPrivilegeEscalation: false`

## Health Probes

Both probe paths are served without a key, so they keep working when keys are set:

- Liveness: `GET /v1/live` (initial delay 10s, period 30s)
- Readiness: `GET /v1/ready` (initial delay 5s, period 10s). It answers 503 until the
  scorer, and the NLI model when enabled, are loaded.

## Chart contract

`tests/helm_chart_contract.py` renders the chart with `helm template` and checks it
against the server:

- the probe paths are served routes that need no key;
- the key secret reaches `DIRECTOR_API_KEYS`;
- the arguments are flags `serve` parses;
- every writable path is a mounted volume;
- the GPU limit keeps the CPU and memory limits.

CI runs it with a checksum-pinned Helm in the type-check job.
