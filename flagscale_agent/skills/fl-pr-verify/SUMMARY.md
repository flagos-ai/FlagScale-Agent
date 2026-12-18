<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# FL-PR-Verify — Summary

Review CI coverage for a vllm-plugin-FL or sglang-plugin-FL pull request without changing it.

**Load when**: a reviewer wants to know which platforms should be tested, what actually ran at this revision, or whether the changed backend path was exercised.

**Workflow**: pin base and head → map changed files to required tests → inspect jobs, steps and dispatch evidence → report per-platform verdicts.

**Key principles**:

- Distinguish the affected platforms from the CI matrix and the devices actually tested.
- A stale green check, a skipped job or an unintended fallback cannot verify a changed path.
- Keep follow-up actions separate from the review; never trigger jobs or modify the PR.

**Completion gate**: each expected scope has a verdict and a supporting link or a named evidence gap. Report the smallest next check for any unresolved item.
