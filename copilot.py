"""Public retention-copilot entry point."""
from part_d import retention_briefs

def build_brief(subscriber_id):
    """Build briefs for the priority file and return the requested subscriber's result."""
    retention_briefs()
    import json
    from pathlib import Path
    path=Path(__file__).parent/'outputs/retention_briefs.jsonl'
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if row['subscriber_id']==subscriber_id: return row
    raise KeyError(f'{subscriber_id} is not in outputs/retention_priority.csv')

if __name__=='__main__':
    from part_d import main
    main()
