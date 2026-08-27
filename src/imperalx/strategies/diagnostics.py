@dataclass
class StrategyGenerationResult:
    candidates: list[StrategyCandidate]
    rejected_count: int
    rejection_reasons: dict[str, int]