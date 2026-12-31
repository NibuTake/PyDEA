import multiprocessing
from dataclasses import dataclass
from typing import Callable, Generic, List, TypeVar

T = TypeVar("T")


@dataclass
class NumberOfJobs:
    _n_jobs: int = 1

    def __post_init__(self) -> None:
        self._minimum_job_validation()

    def _minimum_job_validation(self) -> None:
        if self._n_jobs < 1:
            raise ValueError("The number of parallel jobs must >= 1.")
        self._n_jobs = min(self._n_jobs, multiprocessing.cpu_count())

    @property
    def value(self) -> int:
        return self._n_jobs


@dataclass
class MultiProcessor(Generic[T]):
    _solver_function: Callable[[int], T]
    _n_dmus: int

    def solve(self, n_jobs: int) -> List[T]:
        if n_jobs <= 1:
            return [self._solver_function(j) for j in range(self._n_dmus)]
        else:
            pool = multiprocessing.Pool(n_jobs)

            problem_processes = []
            for j in range(self._n_dmus):
                problem_processes.append(
                    pool.apply_async(self._solver_function, args=(j,))
                )

            pool.close()
            pool.join()

            return [problem.get() for problem in problem_processes]
