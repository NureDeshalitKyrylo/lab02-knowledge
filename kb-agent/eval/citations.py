"""Check final-answer Obsidian citations against retrieved observations."""

import json
import re
import sys
from pathlib import Path

CITATION_RE = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE_RE = re.compile(r'source="\[\[([^\]]+)\]\]"')


def check_citations(answer: str, observations: list[str]) -> dict:
    cited = CITATION_RE.findall(answer or "")
    retrieved: set[str] = set()
    for observation in observations:
        retrieved.update(SOURCE_RE.findall(observation or ""))
    titles = {source.split("#", 1)[0] for source in retrieved}
    valid = [citation for citation in cited
             if citation in retrieved or citation.split("#", 1)[0] in titles]
    return {"cited": len(cited), "valid": len(valid),
            "invalid": sorted(set(cited) - set(valid)),
            "grounded": bool(cited) and len(valid) == len(cited)}


def main() -> None:
    path = Path(sys.argv[1])
    data = json.loads(path.read_text(encoding="utf-8"))
    observations = [item.get("observation", "") for item in data.get("trace", [])]
    print(json.dumps(check_citations(data.get("final_answer", ""), observations),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
