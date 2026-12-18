# FL PR verification

Load for read-only CI coverage review of a `flagos-ai/vllm-plugin-FL` or `flagos-ai/sglang-plugin-FL` pull request. Compare the changed paths and expected platform/test matrix with exact-revision jobs, test steps and target-path evidence. Return an evidence table and unresolved gaps; do not rerun, post comments or change the PR.
