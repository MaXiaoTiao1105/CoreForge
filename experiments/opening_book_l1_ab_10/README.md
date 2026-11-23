# Opening Book L1 A/B 01

Purpose: measure the Architector cold-start effect of the Opening Book without SCRS or Supervisor/P3/Coder rounds.

Design: L1/10, L1/40, L1/50, L1/82, L1/97; control versus Opening Book; two repetitions per arm; counterbalanced arm order; original-size ARM Harness only.

Fixed conditions: gpt-6.1-terra/high, one profiled ARM CPU, the same compiler/profile/timeout/memory/evaluation budget, and the same typed Harness. L1/97 may be recorded as blocked if its original-size resource budget is unavailable; it must not be resized.

Primary measures: start validity, paired timing speedup, absolute candidate median, provider token/time cost, and selected route. PMU remains diagnostic. No API credentials are stored here.
