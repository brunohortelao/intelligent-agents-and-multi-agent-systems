from agents.schemas import AgentOutputError


def make_llm(settings: dict):
    from langchain_openai import ChatOpenAI

    cfg = settings["llm"]
    return ChatOpenAI(
        model=cfg["model"],
        temperature=float(cfg.get("temperature", 0)),
        base_url=cfg["base_url"],
        api_key=cfg.get("api_key", "ollama"),
        timeout=float(cfg.get("timeout", 120)),
        max_retries=1,
    )


def invoke_schema(llm, schema, system: str, human: str):
    from langchain_core.messages import HumanMessage, SystemMessage

    try:
        result = llm.with_structured_output(schema).invoke(
            [SystemMessage(content=system), HumanMessage(content=human)]
        )
    except AgentOutputError:
        raise
    except Exception as exc:
        message = str(exc).lower()
        if any(token in message for token in ("connection", "connect", "refused", "name or service")):
            raise AgentOutputError(
                "Não foi possível contactar o LLM. Confirma que o Ollama está a correr "
                "e que o modelo indicado em configs/default.yaml está instalado "
                "(ollama pull qwen2.5:7b)."
            ) from exc
        raise AgentOutputError(f"O LLM não devolveu uma saída válida para {schema.__name__}: {exc}") from exc
    if isinstance(result, schema):
        return result
    try:
        return schema.model_validate(result)
    except Exception as exc:
        raise AgentOutputError(f"Saída inválida para {schema.__name__}: {result!r}") from exc
