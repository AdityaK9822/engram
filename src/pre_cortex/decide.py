import json
from http.client import HTTPConnection, HTTPException

MODEL = "tev1:4b"


def choose(
    state: dict, questions: dict[str, tuple[str, dict[str, str]]]
) -> dict[str, str] | None:
    """Return choices above the probability cutoff, or None if Ollama failed."""
    body = json.dumps(
        {
            "model": MODEL,
            "state": state,
            "questions": {
                name: {"type": "choice", "instructions": prompt, "criteria": options}
                for name, (prompt, options) in questions.items()
            },
        },
        ensure_ascii=False,
    ).encode()
    connection = HTTPConnection("127.0.0.1", 11434, timeout=8)
    try:
        connection.request(
            "POST", "/v1/systemone", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            return None
        answers = json.loads(response.read(65536))["answers"]
        choices = {}
        for name, (_, options) in questions.items():
            answer = answers[name]
            choice = answer["choice"]
            if answer["type"] != "choice" or choice not in options:
                return None
            probability = answer["probabilities"][choice]
            if type(probability) not in (float, int) or not 0 <= probability <= 1:
                return None
            if probability >= 0.8:
                choices[name] = choice
        return choices
    except (OSError, HTTPException, ValueError, KeyError, TypeError):
        return None
    finally:
        connection.close()
