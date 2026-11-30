"""Token identity checks required before replay optimization."""

def require_prompt_match(rebuilt, recorded):
    if rebuilt != recorded:
        first = next((i for i, (a, b) in enumerate(zip(rebuilt, recorded)) if a != b), min(len(rebuilt), len(recorded)))
        raise ValueError(f'Replay prompt differs from recorded tokens at position {first}; refusing training')
