"use strict";

const form = document.getElementById("translate-form");
const statusLine = document.getElementById("status");
const responseBox = document.getElementById("response");
const translationPanel = document.getElementById("translation-panel");
const translation = document.getElementById("translation");
const buttons = [...document.querySelectorAll("button")];
let busy = false;

async function sendRequest(path, body) {
  if (busy) return;
  busy = true;
  buttons.forEach(button => { button.disabled = true; });
  translationPanel.hidden = true;
  translation.textContent = "";
  statusLine.textContent = `Sending ${body ? "POST" : "GET"} ${path}…`;
  responseBox.textContent = "Waiting for the model worker…";
  try {
    const response = await fetch(path, body ? {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    } : {});
    const data = await response.json();
    statusLine.textContent = `${response.status} ${response.statusText} · ${path}`;
    responseBox.textContent = JSON.stringify(data, null, 2);
    if (response.ok && typeof data.translation === "string") {
      translation.textContent = data.translation || "(No text generated)";
      translationPanel.hidden = false;
    }
  } catch (error) {
    statusLine.textContent = "Request failed";
    responseBox.textContent = `Could not reach the app: ${error.message}`;
  } finally {
    busy = false;
    buttons.forEach(button => { button.disabled = false; });
  }
}

form.addEventListener("submit", event => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  sendRequest("/translate", {
    text: document.getElementById("text").value,
    max_new_tokens: Number(document.getElementById("max-tokens").value)
  });
});

document.querySelectorAll("[data-endpoint]").forEach(button => {
  button.addEventListener("click", () => sendRequest(button.dataset.endpoint));
});
