const OpenAI = require("openai");
const kb = require("../kb");   // 注意：在 api/ 里，要用 ../ 回到根目录

const client = new OpenAI({
  apiKey: process.env.DASHSCOPE_API_KEY,
  baseURL: "https://dashscope.aliyuncs.com/compatible-mode/v1",
});

async function embed(texts) {
  const res = await client.embeddings.create({ model: "text-embedding-v3", input: texts });
  return res.data.map(d => d.embedding);
}
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) { dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]; }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

let kbVectors = null;
async function buildIndex() {
  if (kbVectors) return kbVectors;
  kbVectors = await embed(kb.map(x => x.title + "：" + x.content));
  return kbVectors;
}

module.exports = async (req, res) => {
  const question = (req.body && req.body.text ? req.body.text : "").toString();
  if (!question) { res.status(400).end("no text"); return; }
  try {
    const vectors = await buildIndex();
    const [qv] = await embed([question]);
    let best = null, bestScore = -1;
    vectors.forEach((v, i) => { const s = cosine(qv, v); if (s > bestScore) { bestScore = s; best = kb[i]; } });

    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.setHeader("X-Source", encodeURIComponent(best.title + "（相似度 " + bestScore.toFixed(3) + "）"));

    const stream = await client.chat.completions.create({
      model: "qwen4-max",
      messages: [
        { role: "system", content: "你是严谨的医疗科普助手。只根据【参考资料】回答；资料里没有的不要编造，直接说明资料未提及。回答简洁分条。" },
        { role: "user", content: `参考资料：${best.content}\n\n问题：${question}` },
      ],
      stream: true,
    });
    for await (const chunk of stream) res.write(chunk.choices[0]?.delta?.content || "");
    res.end();
  } catch (e) {
    res.status(500).end("error: " + e.message);
  }
};