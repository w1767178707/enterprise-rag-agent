from .llm import LLMClient
from ..config import Settings


class AgenticQueryPlanner:
    def __init__(self, llm: LLMClient, settings: Settings):
        self.llm = llm
        self.settings = settings

    async def plan(self, question: str, tenant_id: str) -> dict:
        system = "你是企业知识库检索规划器。必须输出 JSON。字段包括 intent, sub_queries, filters, need_more_context。sub_queries 最多 4 个，应该覆盖原问题的关键词检索、语义检索和可能的同义改写。"
        user = f"问题：{question}\n租户：{tenant_id}\n请输出 JSON。"
        result = await self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], json_mode=True, purpose="query_planning")
        data = self.llm.parse_json(result["content"])
        sub = data.get("sub_queries") or []
        if not isinstance(sub, list):
            sub = [question]
        cleaned = []
        for item in sub:
            if isinstance(item, str) and item.strip() and item.strip() not in cleaned:
                cleaned.append(item.strip())
        if question not in cleaned:
            cleaned.insert(0, question)
        data["sub_queries"] = cleaned[: self.settings.agentic_max_sub_queries]
        data["used_llm"] = result["used_llm"]
        data["model"] = result["model"]
        return data
