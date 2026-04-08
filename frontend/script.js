const API_URL = "http://127.0.0.1:5000";
const form = document.getElementById("predict-form");
const resultEl = document.getElementById("result");

const LABELS = {
  0: "Cédula autêntica",
  1: "Cédula falsificada",
};

function showResult(text, type) {
  resultEl.textContent = text;
  resultEl.className = "result " + type;
  resultEl.style.display = "flex";
}

function clearResult() {
  resultEl.textContent = "";
  resultEl.className = "result";
  resultEl.style.display = "none";
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearResult();

  const payload = {
    variance: parseFloat(form.variance.value),
    skewness: parseFloat(form.skewness.value),
    curtosis: parseFloat(form.curtosis.value),
    entropy: parseFloat(form.entropy.value),
  };

  if (Object.values(payload).some((v) => Number.isNaN(v))) {
    showResult("Preencha todos os campos com números válidos.", "error");
    return;
  }

  try {
    const res = await fetch(`${API_URL}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      showResult(
        data.error || "Não foi possível processar. Tente novamente.",
        "error"
      );
      return;
    }

    const pred = Math.round(Number(data.prediction));
    const label = LABELS[pred] ?? `Classe ${pred}`;
    const isFake = pred === 1;
    showResult(label, isFake ? "success fake" : "success");
  } catch (err) {
    showResult(
      "Erro de conexão. Verifique se o servidor está em execução.",
      "error"
    );
  }
});
