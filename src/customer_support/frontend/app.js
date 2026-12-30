const conversations = "/api/v1/conversations";
const availability = document.querySelector("#availability");
const newChat = document.querySelector("#new-conversation");
const messages = document.querySelector("#messages");
const confirmation = document.querySelector("#confirmation");
const loading = document.querySelector("#loading");
const error = document.querySelector("#error");
const form = document.querySelector("form");
const input = form.querySelector("textarea");
const sendButton = form.querySelector("button");

let conversation = null;
let busy = false;

async function request(path, body) {
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(30000),
  });
  if (!response.ok) throw response;
  return response.json();
}

function showAvailability(status, text) {
  availability.dataset.status = status;
  availability.textContent = text;
}

function updateControls() {
  const disabled = busy || !conversation || availability.dataset.status !== "ready";
  newChat.disabled = busy;
  input.disabled = disabled;
  sendButton.disabled = disabled || !input.value.trim();
  for (const button of document.querySelectorAll(".actions button, .rating button")) {
    button.disabled = disabled || Boolean(button.closest("[data-submitted]"));
  }
  for (const button of confirmation.querySelectorAll("button")) {
    button.disabled = disabled || confirmation.hidden;
  }
}

async function run(task, feedback = false) {
  if (busy) return;
  busy = true;
  loading.hidden = false;
  error.hidden = true;
  updateControls();
  loading.scrollIntoView({ block: "nearest" });
  try {
    await task();
  } catch (failure) {
    const status = failure.status;
    if (!status || status === 503 || availability.dataset.status === "unknown") {
      showAvailability("unavailable", "Service unavailable");
    }
    if (feedback) {
      error.textContent = "We couldn't verify your rating. It won't be sent again.";
      if (availability.dataset.status === "unavailable") {
        error.textContent += " Start a new conversation when service returns.";
      }
    } else if (status === 422 && conversation) {
      error.textContent = "Check your message and try again.";
    } else {
      conversation = null;
      confirmation.hidden = true;
      error.textContent = status === 409 || status === 404
        ? "This conversation is no longer current. Start a new conversation."
        : "The request could not be verified. Start a new conversation when available.";
    }
    error.hidden = false;
  } finally {
    busy = false;
    loading.hidden = true;
    updateControls();
    const target = !error.hidden ? error : confirmation.hidden ? input : confirmation;
    target.focus({ preventScroll: true });
    target.scrollIntoView({ block: "nearest" });
  }
}

function startConversation() {
  return run(async () => {
    showAvailability("unknown", "Checking service…");
    const readiness = await request("/ready");
    if (readiness.status !== "ok") throw new Error();
    showAvailability("ready", "Service available");
    if (conversation?.confirmation_id) {
      const { conversation_id, version } = conversation;
      await request(conversations + "/reset", { conversation_id, version });
    }
    const created = await request(conversations, {});
    if (!created.conversation_id || !created.version || created.state !== "idle") {
      throw new Error();
    }
    conversation = created;
    confirmation.hidden = true;
    messages.replaceChildren();
    input.value = "";
  });
}

function appendTurn(message, reply) {
  const user = document.querySelector("#user-message").content.cloneNode(true);
  const assistant = document.querySelector("#assistant-message").content.cloneNode(true);
  user.querySelector(".bubble").textContent = message;
  assistant.querySelector(".bubble").textContent = reply.response;
  assistant.querySelector(".rating").dataset.sequence = reply.reply_sequence;
  messages.append(user, assistant);
}

function send(message) {
  if (!conversation || input.disabled || !message.trim()) return;
  const { conversation_id, version, confirmation_id } = conversation;
  return run(async () => {
    const reply = await request("/api/v1/chat", {
      conversation_id, version, message, confirmation_id,
    });
    if (reply.conversation_id !== conversation_id || !reply.version ||
        !Number.isInteger(reply.reply_sequence) || typeof reply.response !== "string") {
      throw new Error();
    }
    const pending = reply.state === "awaiting_confirmation" && reply.confirmation_id;
    conversation = { conversation_id, version: reply.version, confirmation_id: pending || null };
    confirmation.hidden = !pending;
    appendTurn(message, reply);
    if (input.value === message) input.value = "";
  });
}

newChat.addEventListener("click", startConversation);
input.addEventListener("input", updateControls);
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!event.repeat) form.requestSubmit();
  }
});
form.addEventListener("submit", event => {
  event.preventDefault();
  send(input.value);
});
for (const button of document.querySelectorAll(".actions button")) {
  button.addEventListener("click", () => send(button.dataset.message));
}
for (const button of confirmation.querySelectorAll("button")) {
  button.addEventListener("click", () => {
    if (conversation?.confirmation_id) send(button.value);
  });
}

messages.addEventListener("click", event => {
  const button = event.target.closest("button[name=rating]");
  if (!button || button.disabled || busy || !conversation) return;
  const group = button.closest(".rating");
  const rating = Number(button.value);
  const path = `${conversations}/${conversation.conversation_id}/replies/${group.dataset.sequence}/feedback`;
  group.dataset.submitted = "true";
  run(async () => {
    const result = await request(path, { rating });
    if (result.status !== "recorded") throw new Error();
    group.querySelector("span").textContent = "Rating recorded";
    for (const star of group.querySelectorAll("button")) {
      star.textContent = Number(star.value) <= rating ? "★" : "☆";
    }
  }, true);
});

startConversation();
