let sessionId = null;

const messagesEl = document.getElementById("messages");
const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const attachBtn = document.getElementById("attach-btn");
const uploadForm = document.getElementById("upload-form");
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const selectedFileName = document.getElementById("selected-file-name");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");
const documentsList = document.getElementById("documents-list");
const refreshDocsBtn = document.getElementById("refresh-docs-btn");
const newChatBtn = document.getElementById("new-chat-btn");
const healthPill = document.getElementById("health-pill");
const healthDot = document.getElementById("health-dot");

const approvalsBtn = document.getElementById("approvals-btn");
const pendingApprovalsBadge = document.getElementById("pending-approvals-badge");
const approvalsModal = document.getElementById("approvals-modal");
const closeApprovalsBtn = document.getElementById("close-approvals-btn");
const refreshApprovalsBtn = document.getElementById("refresh-approvals-btn");
const approvalsSummary = document.getElementById("approvals-summary");
const approvalsList = document.getElementById("approvals-list");

const AI_BADGE_SVG = `
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M12 3a7.5 7.5 0 0 0-5.4 12.7c.4.4.7 1 .7 1.6V18a2 2 0 0 0 2 2h5.4a2 2 0 0 0 2-2v-.7c0-.6.3-1.2.7-1.6A7.5 7.5 0 0 0 12 3z" />
    <path d="M9.5 22h5" />
    <path d="M12 7.2l.9 2.1 2.1.9-2.1.9-.9 2.1-.9-2.1-2.1-.9 2.1-.9.9-2.1z" fill="currentColor" stroke="none" />
  </svg>
`;

const USER_BADGE_SVG = `
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <circle cx="12" cy="8" r="4" fill="currentColor" fill-opacity="0.22" />
    <path d="M4.5 20a7.5 7.5 0 0 1 15 0" />
  </svg>
`;

const TRASH_SVG = `
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <polyline points="3 6 5 6 21 6" />
    <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
    <path d="M10 11v6M14 11v6" />
    <path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" />
  </svg>
`;

let apiPromptInFlight = null;

async function requestKeyOnce(storageKey, promptLabel) {
  if (apiPromptInFlight) {
    return apiPromptInFlight;
  }
  apiPromptInFlight = Promise.resolve().then(() => {
    const entered = window.prompt(promptLabel);
    if (entered && entered.trim()) {
      const cleaned = entered.trim();
      sessionStorage.setItem(storageKey, cleaned);
      return cleaned;
    }
    return null;
  });
  try {
    return await apiPromptInFlight;
  } finally {
    apiPromptInFlight = null;
  }
}

async function apiFetch(url, options = {}, { admin = false, silentAuth = false } = {}) {
  const storageKey = admin ? "ragflow_admin_key" : "ragflow_api_key";
  const headers = new Headers(options.headers || {});
  const savedKey = sessionStorage.getItem(storageKey);
  if (savedKey && !headers.has("X-API-Key")) {
    headers.set("X-API-Key", savedKey);
  }
  let res = await fetch(url, { ...options, headers });
  if ((res.status === 401 || res.status === 403) && !silentAuth) {
    const label = admin
      ? "Enter your RAGFlow AI Admin Key (ADMIN_API_KEY):"
      : "Enter your RAGFlow AI API Key (APP_API_KEY):";
    const key = await requestKeyOnce(storageKey, label);
    if (key) {
      headers.set("X-API-Key", key);
      res = await fetch(url, { ...options, headers });
    }
  }
  return res;
}

async function extractErrorDetail(res) {
  let detail = res.statusText || "Request failed";
  try {
    const data = await res.json();
    if (data && data.detail) {
      if (Array.isArray(data.detail)) {
        detail = data.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
      } else {
        detail = String(data.detail);
      }
    }
  } catch {
    // keep default statusText if response is not JSON
  }
  return `Error ${res.status}: ${detail}`;
}

function createWelcomeCard() {
  const card = document.createElement("div");
  card.className = "welcome-card";

  const accent = document.createElement("div");
  accent.className = "welcome-accent";
  accent.setAttribute("aria-hidden", "true");
  accent.innerHTML = `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
      <path d="M12 3l1.9 4.5L18.5 9l-4.6 1.5L12 15l-1.9-4.5L5.5 9l4.6-1.5L12 3z" />
      <path d="M5 17l.9 2.1L8 20l-2.1.9L5 23l-.9-2.1L2 20l2.1-.9L5 17z" />
    </svg>
  `;

  const paragraph = document.createElement("p");
  paragraph.append(
    document.createTextNode(
      "Ask a question about your uploaded company documents. Answers are retrieved from Pinecone and generated locally with "
    )
  );
  const strong = document.createElement("strong");
  strong.textContent = healthPill.dataset.chatModel || "qwen2.5:3b";
  paragraph.append(strong, document.createTextNode("."));

  card.append(accent, paragraph);
  return card;
}

function renderSources(sourcesEl, sources) {
  sourcesEl.innerHTML = "";
  if (!sources || sources.length === 0) return;
  for (const s of sources) {
    const pill = document.createElement("span");
    pill.className = "source-pill";
    const name = s.filename || s.document_id || "Document";
    pill.textContent = `[${s.index || "•"}] ${name} (${s.score})`;
    sourcesEl.appendChild(pill);
  }
}

function appendMessage(role, text, sources = [], { loading = false } = {}) {
  const row = document.createElement("div");
  row.className = `message-row ${role}`;

  const avatar = document.createElement("div");
  avatar.className = `avatar-badge ${role === "user" ? "user" : "ai"}${loading ? " thinking" : ""}`;
  avatar.innerHTML = role === "user" ? USER_BADGE_SVG : AI_BADGE_SVG;

  const content = document.createElement("div");
  content.className = "message-content";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  if (loading) {
    bubble.innerHTML =
      '<div class="typing-dots" aria-label="Generating response"><span></span><span></span><span></span></div>';
  } else {
    bubble.textContent = text;
  }
  content.appendChild(bubble);

  const sourcesEl = document.createElement("div");
  sourcesEl.className = "sources";
  if (sources.length > 0) {
    renderSources(sourcesEl, sources);
    content.appendChild(sourcesEl);
  }

  if (role === "user") {
    row.appendChild(content);
    row.appendChild(avatar);
  } else {
    row.appendChild(avatar);
    row.appendChild(content);
  }

  messagesEl.appendChild(row);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return { row, avatar, content, bubble, sourcesEl };
}

function setUploadStatus(message, state = "") {
  uploadStatus.textContent = message;
  uploadStatus.className = state ? `status-text ${state}` : "status-text";
}

function updateSelectedFileLabel() {
  if (fileInput.files && fileInput.files.length > 0) {
    selectedFileName.textContent = `Selected: ${fileInput.files[0].name}`;
  } else {
    selectedFileName.textContent = "PDF, DOCX, TXT, MD, CSV, JSON, Images";
  }
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    healthPill.dataset.chatModel = data.chat_model;
    healthPill.textContent = `Status: ${data.status} | Embed: ${data.embed_model} | Chat: ${data.chat_model}`;
    healthPill.className = `health-pill ${data.status}`;
    healthDot.className = `status-dot ${data.status}`;
  } catch {
    healthPill.textContent = "Status: unavailable";
    healthPill.className = "health-pill degraded";
    healthDot.className = "status-dot degraded";
  }
}

async function loadDocuments() {
  documentsList.innerHTML = "<li class='doc-meta'>Loading documents...</li>";
  try {
    const res = await apiFetch("/api/documents");
    if (!res.ok) {
      throw new Error(await extractErrorDetail(res));
    }
    const data = await res.json();
    const docs = data.documents || [];
    if (docs.length === 0) {
      documentsList.innerHTML = "<li class='doc-meta'>No documents uploaded yet.</li>";
      return;
    }

    documentsList.innerHTML = "";
    for (const doc of docs) {
      const li = document.createElement("li");
      li.className = "doc-item";

      const main = document.createElement("div");
      main.className = "doc-main";

      const dot = document.createElement("span");
      dot.className = `doc-dot ${doc.status || "pending"}`;

      const info = document.createElement("div");
      info.className = "doc-info";

      const nameEl = document.createElement("div");
      nameEl.className = "doc-name";
      const displayTitle = doc.title || doc.filename;
      nameEl.title = displayTitle;
      nameEl.textContent = displayTitle;

      const metaEl = document.createElement("div");
      metaEl.className = "doc-meta";
      const countText = doc.chunk_count ? `${doc.chunk_count} chunks` : `v${doc.current_version || 1}`;
      metaEl.textContent = `${doc.status} • ${countText}`;

      info.appendChild(nameEl);
      info.appendChild(metaEl);
      main.appendChild(dot);
      main.appendChild(info);

      const delBtn = document.createElement("button");
      delBtn.className = "icon-delete-btn";
      delBtn.type = "button";
      delBtn.title = `Delete ${displayTitle}`;
      delBtn.setAttribute("aria-label", `Delete ${displayTitle}`);
      delBtn.innerHTML = TRASH_SVG;
      delBtn.onclick = async () => {
        delBtn.disabled = true;
        try {
          const delRes = await apiFetch(`/api/documents/${encodeURIComponent(doc.id)}`, {
            method: "DELETE",
          });
          if (!delRes.ok) {
            setUploadStatus(await extractErrorDetail(delRes), "error");
          }
          await loadDocuments();
        } finally {
          delBtn.disabled = false;
        }
      };

      li.appendChild(main);
      li.appendChild(delBtn);
      documentsList.appendChild(li);
    }
  } catch (err) {
    documentsList.innerHTML = "";
    const li = document.createElement("li");
    li.className = "doc-meta";
    li.textContent = err.message;
    documentsList.appendChild(li);
  }
}

async function loadApprovals({ updateBadgeOnly = false } = {}) {
  if (!updateBadgeOnly) {
    approvalsList.innerHTML = "<div class='doc-meta'>Loading approvals...</div>";
  }
  try {
    const res = await apiFetch("/api/approvals", {}, { admin: true, silentAuth: updateBadgeOnly });
    if (!res.ok) {
      throw new Error(await extractErrorDetail(res));
    }
    const data = await res.json();
    const approvals = data.approvals || [];
    const pendingCount = approvals.filter(
      (a) => String(a.status).toLowerCase() === "pending"
    ).length;

    pendingApprovalsBadge.textContent = String(pendingCount);
    pendingApprovalsBadge.classList.toggle("hidden", pendingCount === 0);

    if (updateBadgeOnly) return;

    approvalsSummary.textContent = `${pendingCount} pending · ${approvals.length} total`;
    approvalsList.replaceChildren();

    if (approvals.length === 0) {
      const empty = document.createElement("div");
      empty.className = "doc-meta";
      empty.textContent =
        "No approval requests yet. Action requests (e.g., delete, export, update policy) appear here for review.";
      approvalsList.appendChild(empty);
      return;
    }

    for (const item of approvals) {
      const card = document.createElement("div");
      card.className = "approval-card";

      const top = document.createElement("div");
      top.className = "approval-top";

      const questionEl = document.createElement("div");
      questionEl.className = "approval-question";
      questionEl.textContent = item.question;

      const statusBadge = document.createElement("span");
      statusBadge.className = `approval-status ${item.status}`;
      statusBadge.textContent = item.status;

      top.append(questionEl, statusBadge);
      card.appendChild(top);

      const meta = document.createElement("div");
      meta.className = "approval-meta";
      const created = item.created_at ? new Date(item.created_at).toLocaleString() : "";
      meta.textContent = `Requested by ${item.requester} · ${created}`;
      card.appendChild(meta);

      if (String(item.status).toLowerCase() === "pending") {
        const actions = document.createElement("div");
        actions.className = "approval-actions";

        for (const [label, approve, cls] of [
          ["Approve", true, "approve-btn"],
          ["Reject", false, "reject-btn"],
        ]) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = cls;
          btn.textContent = label;
          btn.onclick = async () => {
            btn.disabled = true;
            try {
              const decRes = await apiFetch(
                `/api/approvals/${encodeURIComponent(item.id)}/decision`,
                {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ approve }),
                },
                { admin: true }
              );
              if (!decRes.ok) {
                throw new Error(await extractErrorDetail(decRes));
              }
              await loadApprovals();
            } catch (err) {
              approvalsSummary.textContent = err.message;
              btn.disabled = false;
            }
          };
          actions.appendChild(btn);
        }
        card.appendChild(actions);
      } else {
        const reviewed = document.createElement("div");
        reviewed.className = "approval-meta";
        const reviewedAt = item.reviewed_at ? new Date(item.reviewed_at).toLocaleString() : "";
        reviewed.textContent = `Reviewed by ${item.reviewer || "admin"} · ${reviewedAt} · Decision logged only`;
        card.appendChild(reviewed);
      }

      approvalsList.appendChild(card);
    }
  } catch (err) {
    if (!updateBadgeOnly) {
      approvalsSummary.textContent = err.message;
      approvalsList.replaceChildren();
    }
  }
}

function openApprovalsModal() {
  approvalsModal.classList.remove("hidden");
  loadApprovals();
}

function closeApprovalsModal() {
  approvalsModal.classList.add("hidden");
}

approvalsBtn.addEventListener("click", openApprovalsModal);
closeApprovalsBtn.addEventListener("click", closeApprovalsModal);
refreshApprovalsBtn.addEventListener("click", () => loadApprovals());
approvalsModal.addEventListener("click", (e) => {
  if (e.target === approvalsModal) closeApprovalsModal();
});

fileInput.addEventListener("change", updateSelectedFileLabel);

if (dropzone) {
  ["dragenter", "dragover"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evtName) => {
    dropzone.addEventListener(evtName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      fileInput.files = files;
      updateSelectedFileLabel();
    }
  });
}

attachBtn.addEventListener("click", () => {
  fileInput.click();
});

uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  uploadBtn.disabled = true;
  setUploadStatus("Uploading to S3, extracting text, and indexing via Ollama...");

  try {
    const res = await apiFetch("/api/documents/upload", {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(await extractErrorDetail(res));
    }
    const data = await res.json();
    setUploadStatus(
      `Indexed ${data.filename} (${data.chunk_count} chunks, ${data.embedding_dim}d).`,
      "success"
    );
    fileInput.value = "";
    updateSelectedFileLabel();
    await loadDocuments();
  } catch (err) {
    setUploadStatus(err.message, "error");
    await loadDocuments();
  } finally {
    uploadBtn.disabled = false;
  }
});

questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 130)}px`;
});

questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  appendMessage("user", question);
  questionInput.value = "";
  questionInput.style.height = "auto";
  sendBtn.disabled = true;

  const assistantMsg = appendMessage("assistant", "", [], { loading: true });
  let latestSources = [];
  let hasFirstToken = false;

  try {
    const res = await apiFetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: sessionId }),
    });

    if (!res.ok || !res.body) {
      throw new Error(await extractErrorDetail(res));
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const line = frame.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.type === "sources") {
          sessionId = payload.session_id;
          latestSources = payload.sources || [];
        } else if (payload.type === "token") {
          if (!hasFirstToken) {
            hasFirstToken = true;
            assistantMsg.avatar.classList.remove("thinking");
            assistantMsg.bubble.textContent = "";
          }
          assistantMsg.bubble.textContent += payload.content;
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (payload.type === "replace") {
          hasFirstToken = true;
          assistantMsg.avatar.classList.remove("thinking");
          assistantMsg.bubble.classList.add("error-bubble");
          assistantMsg.bubble.textContent = payload.content;
          messagesEl.scrollTop = messagesEl.scrollHeight;
        } else if (payload.type === "done") {
          sessionId = payload.session_id;
          latestSources = payload.sources || latestSources;
          if (!hasFirstToken && !assistantMsg.bubble.textContent) {
            assistantMsg.bubble.textContent = "No response generated.";
          }
          if (payload.status === "pending_approval") {
            assistantMsg.bubble.classList.add("hitl-bubble");
            const reviewBtn = document.createElement("button");
            reviewBtn.type = "button";
            reviewBtn.className = "inline-hitl-btn";
            reviewBtn.textContent = "Review Approval →";
            reviewBtn.onclick = openApprovalsModal;
            assistantMsg.content.appendChild(reviewBtn);
            loadApprovals({ updateBadgeOnly: true });
          }
          if (latestSources.length > 0) {
            renderSources(assistantMsg.sourcesEl, latestSources);
            if (!assistantMsg.sourcesEl.parentNode) {
              assistantMsg.content.appendChild(assistantMsg.sourcesEl);
            }
          }
        } else if (payload.type === "error") {
          assistantMsg.avatar.classList.remove("thinking");
          assistantMsg.bubble.classList.add("error-bubble");
          const codePrefix = payload.status ? `Error ${payload.status}: ` : "Error: ";
          assistantMsg.bubble.textContent = `${codePrefix}${payload.detail}`;
        }
      }
    }
  } catch (err) {
    assistantMsg.avatar.classList.remove("thinking");
    assistantMsg.bubble.classList.add("error-bubble");
    assistantMsg.bubble.textContent = err.message;
  } finally {
    assistantMsg.avatar.classList.remove("thinking");
    sendBtn.disabled = false;
  }
});

refreshDocsBtn.addEventListener("click", loadDocuments);
newChatBtn.addEventListener("click", () => {
  sessionId = null;
  messagesEl.innerHTML = "";
  messagesEl.appendChild(createWelcomeCard());
});

checkHealth();
loadDocuments();
loadApprovals({ updateBadgeOnly: true });
