const config = window.RECOMMENDER_CONFIG || {};
const recommendationGrid = document.getElementById("recommendationGrid");
const loadingState = document.getElementById("loadingState");
const resultSummary = document.getElementById("resultSummary");
const statusChip = document.getElementById("statusChip");
const recommendButton = document.getElementById("recommendButton");

function getSkillValues() {
  return ["skill1", "skill2", "skill3"].map((id) => document.getElementById(id).value.trim());
}

function confidenceClass(label) {
  if (label === "High") return "good";
  if (label === "Medium") return "warn";
  return "bad";
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMatchedSkills(skills) {
  if (!skills || !skills.length) {
    return '<span class="matched-item">None</span>';
  }

  return skills.map((skill) => `<span class="matched-item">${escapeHtml(skill)}</span>`).join("");
}

function renderRecommendations(items, coldStart) {
  recommendationGrid.innerHTML = items
    .map((item, index) => {
      const barWidth = Math.max(6, Math.min(100, item.similarity_score * 100));
      return `
        <article class="recommendation-card" style="animation-delay:${index * 90}ms">
          <div class="career-title">${index + 1}. ${escapeHtml(item.career)}</div>
          <div class="score-bar"><span style="--target-width:${barWidth}%; width:${barWidth}%"></span></div>
          <div class="meta-row">
            <span class="pill ${confidenceClass(item.confidence)}">${escapeHtml(item.confidence)} confidence</span>
            <span class="pill">Score: ${item.similarity_score.toFixed(4)}</span>
            ${coldStart ? '<span class="pill bad">Fallback</span>' : ''}
          </div>
          <div class="detail-text">${escapeHtml(item.explanation)}</div>
          <div class="matched-list">${renderMatchedSkills(item.matching_skills)}</div>
          <div class="detail-text"><strong>Relevant skills:</strong> ${item.career_skills.map(escapeHtml).join(', ')}</div>
        </article>
      `;
    })
    .join("");
}

function renderSummary(userSentence, coldStart) {
  resultSummary.classList.remove("hidden");
  resultSummary.innerHTML = `
    <strong>${coldStart ? "No direct match found." : "Strongest matches found."}</strong>
    <div style="margin-top: 8px;">Processed profile: ${escapeHtml(userSentence)}</div>
  `;
}

async function submitSkills() {
  const skills = getSkillValues();
  if (skills.some((skill) => !skill)) {
    statusChip.textContent = "Please fill all 3 skills";
    statusChip.style.color = "var(--warn)";
    return;
  }

  loadingState.classList.remove("hidden");
  recommendationGrid.innerHTML = "";
  resultSummary.classList.add("hidden");
  statusChip.textContent = "Analyzing...";
  statusChip.style.color = "var(--muted)";
  recommendButton.disabled = true;

  try {
    const response = await fetch(config.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skills }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Unable to generate recommendations.");
    }

    statusChip.textContent = payload.cold_start ? "Cold start fallback used" : "Recommendations ready";
    statusChip.style.color = payload.cold_start ? "var(--warn)" : "var(--good)";
    renderSummary(payload.user_sentence, payload.cold_start);
    renderRecommendations(payload.recommendations, payload.cold_start);
  } catch (error) {
    statusChip.textContent = error.message;
    statusChip.style.color = "var(--bad)";
  } finally {
    loadingState.classList.add("hidden");
    recommendButton.disabled = false;
  }
}

recommendButton.addEventListener("click", submitSkills);
document.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    submitSkills();
  }
});
