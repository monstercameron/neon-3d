// Drives the boot splash from the framework loader's own events. It runs inline
// before the deferred loader, so it misses none of them.
(function () {
  "use strict";
  var splash = document.getElementById("n3d-splash");
  var bar = splash.querySelector("[role=progressbar]");
  var fill = bar.firstElementChild;
  var step = splash.querySelector("[data-role=step]");
  var text = splash.querySelector("[data-role=text]");
  var retry = splash.querySelector("button");
  var tileBox = splash.querySelector(".n3d-splash-tiles");
  var COUNT = 16 * 9;
  var tiles = [];
  var done = 0;
  var state = "loading";

  // The visitor's saved mode wins over the system's, as it does in the app.
  try {
    var mode = localStorage.getItem("gwfw.mode");
    if (mode === "light" || mode === "dark") splash.setAttribute("data-mode", mode);
  } catch (e) { /* storage is blocked: follow the system */ }

  // 37 has no factor in common with 144, so this visits every tile once, scattered.
  for (var i = 0; i < COUNT; i++) tileBox.appendChild(document.createElement("i"));
  for (i = 0; i < COUNT; i++) tiles.push(tileBox.children[(i * 37) % COUNT]);

  function setState(s) { state = s; splash.setAttribute("data-state", s); }

  function onProgress(e) {
    if (state !== "loading" || !(e.detail.total > 0)) return;
    var part = Math.min(1, e.detail.loaded / e.detail.total);
    var percent = Math.floor(part * 100);
    for (; done < Math.floor(part * COUNT); done++) tiles[done].setAttribute("data-done", "");
    fill.style.clipPath = "inset(0 " + (100 - part * 100) + "% 0 0)";
    bar.setAttribute("aria-valuenow", percent);
    step.textContent = percent + "%";
    if (part === 1) {
      setState("starting");
      step.textContent = "Starting";
    }
  }

  function onReady() {
    if (state === "done") return;
    stop();
    setState("done");
    // Wait for the fade itself, so its length stays the token's business.
    var fades = splash.getAnimations ? splash.getAnimations().map(function (a) { return a.finished; }) : [];
    Promise.all(fades).catch(function () {}).then(function () { splash.remove(); });
  }

  function onError(e) {
    if (state === "done" || state === "error") return;
    setState("error");
    text.setAttribute("role", "alert");
    text.textContent = navigator.onLine === false
      ? "The report could not load because you are offline. Reconnect, then reload."
      : "The report could not load. Reload to try again.";
    retry.hidden = false;
    if (e && e.detail) console.error("NEON-3D report failed to start:", e.detail.code, e.detail.error);
  }

  // The loader's own banner would say the same thing a second time.
  function onExit(e) { if (state === "error") e.preventDefault(); }

  // A script that does not arrive raises no loader event, only this one.
  function onScriptError(e) { if (e.target && e.target.tagName === "SCRIPT") onError(); }

  function stop() {
    removeEventListener("fw:boot-progress", onProgress);
    removeEventListener("fw:boot-error", onError);
    removeEventListener("fw:exit", onExit);
    removeEventListener("error", onScriptError, true);
  }

  addEventListener("fw:boot-progress", onProgress);
  addEventListener("fw:boot-error", onError);
  addEventListener("fw:exit", onExit);
  addEventListener("error", onScriptError, true);
  addEventListener("fw:ready", onReady, { once: true });
  retry.addEventListener("click", function () { location.reload(); });
})();
