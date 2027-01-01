"""Enterprise RAG document library loader (built-in 12-doc knowledge base + local folder loader)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CorpusDocument:
    doc_id: str
    title: str
    department: str
    body: str
    sample_questions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.doc_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "department": self.department,
            "category": self.department,
            "body": self.body,
            "sample_questions": list(self.sample_questions),
        }


_ENTERPRISE_TEMPLATES: list[tuple[str, str, str, list[str], list[str]]] = [
    (
        "soc2_security_arch",
        "SOC2 Type II Security Architecture",
        "Security & Compliance",
        [
            "1. Encryption & Key Management: All customer data at rest is encrypted using AES-256-GCM with customer-managed KMS keys rotated automatically every 90 days. Data in transit enforces TLS 1.3 with mutual TLS (mTLS) across internal Envoy service meshes.",
            "2. Access Control & Privileged Sessions: Production Kubernetes clusters enforce short-lived OIDC tokens (max TTL 4 hours), hardware FIDO2 MFA, and break-glass approval logged immutably to WORM S3 buckets retained for 7 years.",
            "3. Vulnerability & Patch SLAs: Critical CVEs (CVSS >= 9.0) require emergency mitigation within 24 hours; High CVEs (7.0-8.9) within 7 calendar days; Medium findings within 30 days. Container images are signed via Cosign and scanned at build and admission.",
            "4. Audit Logging & SIEM Retention: All API gateway requests, KMS decrypt calls, and IAM role assumptions stream to the centralized SIEM within 60 seconds with cryptographic hash chaining and 365-day hot retention.",
            "5. Incident Escalation & Customer Notice: Confirmed unauthorized tenant data access triggers P0 escalation to CISO and Legal within 30 minutes and formal customer notification within 24 hours of confirmation.",
        ],
        [
            "What is the remediation SLA for Critical and High CVEs under the SOC2 security policy?",
            "How frequently are KMS encryption keys rotated and what TLS version is required?",
            "What is the customer notification window for a confirmed tenant data breach?",
        ],
    ),
    (
        "vllm_serving_runbook",
        "Production vLLM Serving Runbook",
        "Inference Infrastructure",
        [
            "1. Cluster Topology & Parallelism: Single-node 100B-140B models run Tensor Parallelism (TP=2 or TP=4) over NVLink/PCIe with Automatic Prefix Caching (--enable-prefix-caching) and chunked prefill enabled at max_num_batched_tokens=8192.",
            "2. KV-Cache Memory Budgeting: Target gpu_memory_utilization=0.90-0.92. Alert when vllm:kv_cache_usage_perc exceeds 0.85 for 3 consecutive minutes or when prefix_cache_hit_rate drops below 0.55 on shared-document RAG pools.",
            "3. Prefill Thrashing Triage: When P95 TTFT spikes above 1.2s while decode ITL remains flat, inspect upstream load-balancer stickiness and semantic cache document concentration (HHI). Enable ShadowCache counterfactual eviction to shrink the active miss stream.",
            "4. Rollout & Canary Gates: New model checkpoints and quantization recipes (NVFP4/FP8) deploy to a 5% shadow canary for 2 hours, verifying <0.3% F1 drift and zero NaN logits before shifting 100% of traffic.",
            "5. Graceful Drain Procedure: Mark replica unready on Envoy health check, wait up to 45 seconds for in-flight SSE streams to finish, then send SIGTERM so zero client streams truncate mid-token.",
        ],
        [
            "What KV-cache usage threshold triggers an alert in the vLLM serving runbook?",
            "How do engineers diagnose prefill thrashing when P95 TTFT spikes while ITL is flat?",
            "What canary gates are required before promoting a new FP8 or NVFP4 checkpoint?",
        ],
    ),
    (
        "enterprise_msa_sla",
        "Enterprise SaaS MSA & SLA Terms",
        "Legal & Commercial",
        [
            "1. Availability Commitment: Provider guarantees 99.95% monthly uptime for dedicated inference endpoints and 99.9% for shared serverless APIs, excluding scheduled maintenance windows announced 72 hours in advance.",
            "2. Service Credit Schedule: Monthly uptime between 99.0% and 99.95% earns a 10% invoice credit; 95.0% to 99.0% earns 25%; below 95.0% earns 50%, capped at 50% of the affected monthly recurring fee.",
            "3. Latency Objectives: Dedicated endpoints target P95 Time-to-First-Token <= 450 ms for warm prefix hits (<= 16k tokens) and P95 inter-token latency <= 35 ms under contracted concurrency limits.",
            "4. Data Ownership & Zero Training: Customer retains 100% ownership of prompts, documents, and completions. Provider contractually prohibits using Customer Data to train or fine-tune foundation models unless explicitly opted in via written amendment.",
            "5. Liability Cap & Indemnification: Aggregate liability under the MSA is capped at 12 months of fees paid prior to the claim, except for uncapped IP infringement indemnification and willful confidentiality breaches.",
        ],
        [
            "What service credit applies if monthly uptime drops to 98.2% under the MSA?",
            "What are the P95 TTFT and inter-token latency targets for dedicated endpoints?",
            "What is the aggregate liability cap and what exceptions are carved out?",
        ],
    ),
    (
        "q4_financial_controls",
        "FY26 Financial Controls & GPU CapEx Policy",
        "Finance & Operations",
        [
            "1. GPU Procurement Approvals: Reserved cloud GPU commitments exceeding $150,000/year require VP Engineering + CFO sign-off; on-prem server purchases above $500,000 require Board Audit Committee approval.",
            "2. Unit Economics Guardrails: Enterprise RAG API gross margin must remain >= 68% after GPU depreciation, power/cooling ($0.11/kWh), and vector-DB hosting. Any tenant whose uncached prefill share exceeds 70% triggers automated caching optimization.",
            "3. Multi-Cloud Spend Caps: Hard billing alerts fire at 75%, 90%, and 100% of monthly department budgets. Non-production training clusters auto-suspend after 45 minutes of <5% GPU SM utilization.",
            "4. Revenue Recognition & Metering: Token-metered usage recognizes revenue monthly upon actual consumption verified by immutable gateway logs; committed annual platform minimums amortize ratably over 12 months.",
            "5. Quarterly Cost Audits: FinOps reviews idle GPU capacity, spot vs. reserved mix, and prefix-cache energy savings every quarter, targeting >= 15% YoY reduction in cost per million served tokens.",
        ],
        [
            "What executive approvals are required for GPU commitments over $150k and $500k?",
            "What gross margin floor is required for the Enterprise RAG API?",
            "When do non-production training clusters auto-suspend under the cost policy?",
        ],
    ),
    (
        "incident_response_playbook",
        "P0/P1 Production Incident Playbook",
        "Site Reliability",
        [
            "1. Severity Classification: P0 indicates full service outage, cross-tenant data leakage, or >25% 5xx error rate across primary endpoints. P1 indicates severe latency degradation (P95 > 3x SLA) or single-region failover.",
            "2. Command Roles: Within 10 minutes of paging, assign an Incident Commander (IC), Communications Lead, and Operations Lead in #inc-bridge. Only the IC authorizes rollbacks or region traffic drains.",
            "3. Status Page Cadence: External status updates must post within 15 minutes of P0 declaration and every 30 minutes thereafter until resolved, even when no new root cause is confirmed.",
            "4. Rollback First Principle: If a deployment occurred within the last 60 minutes, execute immediate rollback before deep root-cause debugging. Preserve GPU core dumps and Prometheus snapshots before restarting pods.",
            "5. Blameless Postmortem SLA: A written postmortem with timeline, 5-Whys root cause, detection gap, and owner-assigned corrective actions is due within 3 business days for P0 and 5 business days for P1.",
        ],
        [
            "What defines a P0 versus P1 incident in the playbook?",
            "How quickly must the first external status update be posted during a P0?",
            "Within how many business days must a P0 blameless postmortem be completed?",
        ],
    ),
    (
        "iam_zero_trust_spec",
        "Cloud IAM & Zero-Trust Network Spec",
        "Security & Platform",
        [
            "1. Workload Identity: Every microservice authenticates via SPIFFE/SPIRE X.509 SVIDs rotated hourly. Static API keys and long-lived AWS IAM access keys are prohibited in production environments.",
            "2. Tenant Isolation in Caching Layers: Upstream semantic caches and vector stores strictly partition keys by (tenant_namespace, doc_id, doc_version). Cross-tenant vector similarity search is structurally impossible.",
            "3. Egress Filtering: Inference worker subnets have zero public internet egress; Hugging Face weights and container layers are pulled exclusively from air-gapped internal artifact mirrors.",
            "4. Secret Management: Runtime secrets inject via HashiCorp Vault CSI driver into tmpfs RAM volumes only; secrets are never written to disk or printed in structured JSON logs.",
            "5. Quarterly Access Recertification: Managers must recertify all production IAM group memberships every 90 days; unapproved entitlements auto-revoke 7 days past deadline.",
        ],
        [
            "How are semantic cache keys partitioned to guarantee tenant isolation?",
            "How often are SPIFFE workload identities rotated and are static IAM keys allowed?",
            "Where do inference worker subnets pull model weights from under egress filtering?",
        ],
    ),
    (
        "gdpr_data_retention",
        "Data Retention & GDPR Compliance Standard",
        "Privacy & Legal",
        [
            "1. Retention Windows: Ephemeral inference prompt/response payloads are zero-retention by default (not persisted to disk). Opt-in enterprise audit logs retain for 30 days unless contracted for 90-day compliance archives.",
            "2. Semantic Cache Right-to-Erasure: Upon a tenant document edit or GDPR Article 17 deletion request, POST /admin/invalidate physically deletes all associated answer payloads and vector centroids within 5 seconds (zero resurrection).",
            "3. EU Data Residency: Customers pinned to eu-west (Paris/Frankfurt) route 100% of API termination, embedding computation, vector indexing, and GPU inference strictly within EU member-state data centers.",
            "4. PII Redaction Pipeline: Optional pre-inference PII scrubbers mask SSNs, credit cards, and IBANs before logging telemetry metrics; Prometheus counters never store raw prompt text or user identifiers.",
            "5. Subprocessor Notice: Adding a new infrastructure subprocessor requires 30 days advance written notice to enterprise customers with an objection period.",
        ],
        [
            "How quickly must semantic cache entries be physically deleted on a GDPR erasure request?",
            "What is the default retention policy for inference prompt and response payloads?",
            "How much advance notice is required before adding a new subprocessor?",
        ],
    ),
    (
        "model_deployment_sop",
        "Model Deployment & Quantization SOP",
        "ML Engineering",
        [
            "1. Supported Quantization Formats: Blackwell GPUs (sm_120) standardize on native NVFP4 for 100B+ MoE checkpoints; Hopper (H200/H100) and Ada (6000 Ada) standardize on native FP8 with BF16 attention layers.",
            "2. Accuracy Validation Gate: Every quantized checkpoint must pass internal RAG F1, MMLU-Pro, and SWE-bench Verified regression checks within 1.0 percentage point of its BF16 reference before release.",
            "3. Tokenizer Pinning: Mistral checkpoints enforce --tokenizer-mode mistral with pinned mistral-common versions to prevent silent chat-template or Tekken vocabulary drift across serving replicas.",
            "4. Prefix-Cache Calibration: Before onboarding a new model to production RAG pools, measure cold vs. warm P/R across 4k, 8k, and 16k prompt lengths and verify damped online calibrator convergence.",
            "5. Artifact Checksums: Every safetensors shard is SHA-256 verified against the release manifest before promotion to the production shared NVMe tier.",
        ],
        [
            "Which quantization format is standard on Blackwell versus Hopper/Ada GPUs?",
            "What accuracy tolerance is required when validating a quantized checkpoint against BF16?",
            "Why must Mistral deployments pin --tokenizer-mode mistral and mistral-common?",
        ],
    ),
    (
        "api_rate_limiting_spec",
        "API Gateway Rate-Limiting & Metering Spec",
        "Platform Backend",
        [
            "1. Dual-Bucket Quotas: Every API key enforces both Requests-Per-Minute (RPM) and Tokens-Per-Minute (TPM) via Redis Lua token-bucket scripts with sub-2ms gateway overhead.",
            "2. Cache-Hit Billing Discount: Verified upstream semantic cache hits bill at 15% of standard token pricing and do not consume the tenant's GPU TPM concurrency pool.",
            "3. Priority Lanes & Shedding: Interactive chat traffic (stream=true) receives priority class P1 over batch eval jobs (P3). Under cluster saturation (waiting queue > 64), P3 requests return HTTP 429 with Retry-After jitter.",
            "4. Streaming Accounting: SSE responses inject stream_options.include_usage=true upstream so exact prompt_tokens, cached_tokens, and completion_tokens reconcile against billing ledgers.",
            "5. Header Telemetry: Gateway attaches X-ShadowCache-Status, X-ShadowCache-Policy, and X-RateLimit-Remaining-Tokens on every response for customer observability.",
        ],
        [
            "How are verified semantic cache hits billed and do they consume GPU TPM quota?",
            "When does the gateway shed P3 batch traffic and what HTTP code does it return?",
            "Which response headers expose caching and rate-limit state to customers?",
        ],
    ),
    (
        "vendor_risk_standard",
        "Third-Party Vendor Risk Assessment Standard",
        "Risk & Governance",
        [
            "1. Tiering Criteria: Tier-1 vendors process Customer Data or sit in the production request path (cloud GPUs, vector stores, observability). Tier-2 handles internal corporate data; Tier-3 has zero data access.",
            "2. Required Attestations: All Tier-1 vendors must maintain active SOC2 Type II or ISO 27001 certification, annual third-party penetration tests, and cyber liability insurance >= $10M.",
            "3. Open-Source License Policy: Permissive licenses (Apache 2.0, MIT, BSD) are pre-approved for production serving. Custom open-weight licenses (e.g., non-MaaS clauses) require Legal review before commercial API hosting.",
            "4. Annual Re-Evaluation: Tier-1 vendors undergo annual security questionnaire and uptime SLA review; unresolved High findings pause contract renewals.",
            "5. Exit & Portability Plan: Every Tier-1 dependency must document a 30-day exit plan using open standards (OpenAI API schema, Parquet exports, standard Kubernetes manifests).",
        ],
        [
            "What certifications and insurance coverage are mandatory for Tier-1 vendors?",
            "How are Apache 2.0 models treated compared to custom open-weight licenses?",
            "What exit-plan timeframe must every Tier-1 vendor dependency document?",
        ],
    ),
    (
        "multi_region_dr_guide",
        "Multi-Region Disaster Recovery & Failover Guide",
        "Site Reliability",
        [
            "1. RPO & RTO Targets: Control plane databases maintain RPO <= 5 minutes and RTO <= 15 minutes via synchronous regional replicas and automated DNS health-check failover.",
            "2. Stateless Inference Pools: GPU inference replicas are fully stateless; semantic cache clusters rebuild warm working sets within 120 seconds of regional failover via rolling-window replay.",
            "3. Prefix-Aware Regional Routing: Global Anycast routes requests to the closest healthy region with warm document affinity; cross-region spillover activates automatically when regional KV usage > 92%.",
            "4. Game-Day Drills: Engineering executes live regional failover drills every quarter during off-peak hours, validating zero dropped billing events and <3% P95 latency delta.",
            "5. Cold-Start Capacity Buffer: Each active region maintains 15% warm spare GPU capacity to absorb immediate spillover without triggering autoscaler cold starts.",
        ],
        [
            "What are the control-plane RPO and RTO targets in the DR guide?",
            "At what regional KV usage threshold does cross-region spillover activate?",
            "How much warm spare GPU capacity is maintained per region?",
        ],
    ),
    (
        "gpu_fleet_sizing_guide",
        "On-Prem GPU Fleet Sizing & Power Guide",
        "Hardware & Capacity",
        [
            "1. Power & Cooling Envelope: Each 4x RTX PRO 6000 Blackwell workstation node draws 1.2 kW GPU TDP (~1.6 kW wall); an 8x H200 SXM node draws ~5.6 kW GPU TDP (~7.2 kW wall) requiring high-density rack cooling.",
            "2. VRAM vs. KV Headroom Rule: Size tensor parallelism so model weights occupy <= 75% of aggregate HBM, reserving >= 25% for KV prefix cache and activation spikes. When weights exceed 80%, enable FP8 KV cache.",
            "3. Shared-Document Working Set Sizing: Measure active shared documents (D) vs. single-replica KV document capacity (C_p). Whenever D > 1.5 * C_p and P/R >= 2.5, deploy ShadowCache upstream of vLLM.",
            "4. Multi-Replica Sharding: Above 8 GPUs per model, partition shared documents consistently across replica pools (one ShadowCache controller per replica pool) rather than round-robin scattering.",
            "5. Energy Telemetry Baseline: Record 20 Hz NVML power integration across all visible GPUs during load tests to quantify Joules per 1k served requests alongside P95 latency.",
        ],
        [
            "What GPU power envelope does a 4x Blackwell node draw versus an 8x H200 node?",
            "Under what D/C_p and P/R conditions does the fleet guide recommend deploying ShadowCache?",
            "What weight-to-HBM ratio triggers enabling FP8 KV cache?",
        ],
    ),
]


def load_enterprise_corpus(
    corpus_source: str = "enterprise",
    corpus_dir: str | None = None,
    max_docs: int = 16,
) -> list[CorpusDocument]:
    """Return built-in 12-document Enterprise RAG library plus any files from corpus_dir."""
    docs: list[CorpusDocument] = []

    if corpus_dir:
        root = Path(corpus_dir)
        if root.exists() and root.is_dir():
            exts = {".txt", ".md", ".py", ".rs", ".json", ".csv", ".yaml", ".yml", ".toml", ".log"}
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    try:
                        text = p.read_text(encoding="utf-8", errors="replace").strip()
                    except Exception:
                        continue
                    if len(text) < 100:
                        continue
                    docs.append(
                        CorpusDocument(
                            doc_id=p.stem.replace(" ", "_"),
                            title=p.name,
                            department="Local Corpus",
                            body=(
                                "You are a concise enterprise assistant. Answer directly using only the provided document.\n\n"
                                + text
                            ),
                            sample_questions=[
                                f"Summarize the key requirements in {p.name}.",
                                f"What numerical thresholds or constraints are specified in {p.name}?",
                            ],
                        )
                    )

    if corpus_source != "dir_only":
        for doc_id, title, category, sections, questions in _ENTERPRISE_TEMPLATES:
            header = (
                "You are a concise enterprise RAG assistant. Answer accurately and concisely using only "
                "the provided internal document. Cite the section number when applicable.\n\n"
                f"# {title}\nCategory: {category}\nDocument ID: {doc_id}\n\n"
            )
            body = header + "\n\n".join(sections)
            docs.append(
                CorpusDocument(
                    doc_id=doc_id,
                    title=title,
                    department=category,
                    body=body,
                    sample_questions=list(questions),
                )
            )
    return docs[: max(1, int(max_docs))]
