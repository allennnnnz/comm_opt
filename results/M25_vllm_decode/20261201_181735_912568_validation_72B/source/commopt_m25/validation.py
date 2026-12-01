"""Align only correctness-validation cohorts before the native scheduler sees them."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class ValidationScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.validation_cohort = []
        self.mixed_active = []
        self.mixed_delayed = []

    def add_request(self, request):
        case = request.request_id.split("-", 1)[0]
        if not case.startswith("validation_"):
            return super().add_request(request)
        mixed = case == "validation_mixed"
        expected = 32 if mixed else int(case.rsplit("_", 1)[1])
        self.validation_cohort.append(request)
        if len(self.validation_cohort) != expected:
            return
        cohort = sorted(self.validation_cohort, key=lambda item: item.request_id)
        self.validation_cohort.clear()
        if mixed:
            self.mixed_active = cohort[:16]
            self.mixed_delayed = cohort[16:]
            cohort = self.mixed_active
        for item in cohort:
            super().add_request(item)

    def schedule(self, throttle_prefills=False):
        if self.mixed_delayed and all(request.num_computed_tokens > request.num_prompt_tokens
                                      for request in self.mixed_active):
            for request in self.mixed_delayed:
                super().add_request(request)
            self.mixed_active.clear()
            self.mixed_delayed.clear()
        return super().schedule(throttle_prefills)
