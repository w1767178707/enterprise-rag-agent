const $ = id => document.getElementById(id);
async function postJson(url, data) {
  const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  const payload = await response.json();
  if (!response.ok) throw payload;
  return payload;
}
async function refreshStatus() {
  const response = await fetch("/health");
  const data = await response.json();
  const missing = data.missing || [];
  $("status").textContent = missing.length ? `缺少 API Key：${missing.join(", ")}` : `API 就绪：${data.llm_model} / ${data.embedding_model} / ${data.reranker_model}`;
}
function renderError(error) {
  $("answer").textContent = typeof error === "string" ? error : JSON.stringify(error, null, 2);
}
$("ingestText").onclick = async () => {
  const title = $("title").value || "未命名文档";
  const text = $("docText").value;
  if (!text.trim()) return;
  $("trace").textContent = "Embedding API 调用中...";
  try {
    const data = await postJson("/documents/text", {title, text, tenant_id: "default"});
    $("trace").textContent = JSON.stringify(data, null, 2);
    await refreshStatus();
  } catch (error) {
    renderError(error);
  }
};
$("uploadFile").onclick = async () => {
  const file = $("file").files[0];
  if (!file) return;
  const tags = $("acl").value.split(",").map(x => x.trim()).filter(Boolean);
  const form = new FormData();
  form.append("file", file);
  form.append("tenant_id", "default");
  form.append("acl_tags", JSON.stringify(tags));
  $("trace").textContent = "解析文件并调用 Embedding API...";
  try {
    const response = await fetch("/documents/upload", {method: "POST", body: form});
    const data = await response.json();
    if (!response.ok) throw data;
    $("trace").textContent = JSON.stringify(data, null, 2);
  } catch (error) {
    renderError(error);
  }
};
$("ask").onclick = async () => {
  const question = $("question").value.trim();
  if (!question) return;
  $("answer").textContent = "Agentic 规划、检索、重排序与生成中...";
  try {
    const data = await postJson("/ask", {question, mode: $("mode").value, tenant_id: "default", top_k: 8});
    $("answer").textContent = data.answer || "";
    $("trace").textContent = JSON.stringify(data.retrieval_trace, null, 2);
    $("citations").innerHTML = (data.citations || []).map((c, i) => `<div class="citation"><b>[${i + 1}] ${c.title}</b><div>${c.heading_path || "正文"}</div><p>${c.text.slice(0, 280)}</p><div class="score">score=${Number(c.score).toFixed(4)} · vector=${Number(c.vector_score).toFixed(3)} · bm25=${Number(c.bm25_score).toFixed(3)} · rerank=${Number(c.rerank_score).toFixed(3)}</div></div>`).join("");
  } catch (error) {
    renderError(error);
  }
};
refreshStatus();
