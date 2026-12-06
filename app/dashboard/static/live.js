// Live page: polls /api/status every 500 ms and drives the buttons.
(function () {
  "use strict";
  const POLL_MS = 500;
  const $ = (id) => document.getElementById(id);
  let last = null;     // latest status
  let busy = false;    // a Start/Stop request is in flight
  const LOST = "Lost contact with the dashboard…";

  const NOTES = {
    camera_lost: "Camera lost — detection stopped",
    stop_timeout: "Still closing the last run…",
  };

  function pill(id, text, good) {
    const el = $(id);
    el.textContent = text;
    el.className = "pill " + (good === null ? "" : good ? "good" : "bad");
  }

  function hhmm(iso) {
    return iso ? iso.slice(11, 16) : "";
  }

  function setFeed(on) {
    const feed = $("feed");
    let img = feed.querySelector("img");
    if (on && !img) {
      img = document.createElement("img");
      img.alt = "Live camera";
      img.src = "/video_feed";
      feed.appendChild(img);
      $("feed-off").hidden = true;
    } else if (!on && img) {
      img.src = "";            // closes the stream so the server stops sending
      img.remove();
      $("feed-off").hidden = false;
    }
  }

  function fallLine(a) {
    if (a.sms_in_s !== null && a.sms_in_s !== undefined) return "SMS to caregiver in " + a.sms_in_s + " s";
    // last_status is alert_system.display_status(): "sent" only once textbee accepted it
    if (a.last_status === "sent") return "Caregiver notified";
    if (a.last_status === "sending") return "Sending…";
    if (a.last_status === "failed") return "SMS failed";
    if (a.last_status === "not_sent") return "Not sent (SMS not set up)";
    if (a.last_status === "cancelled") return "Cancelled — I'm OK";
    if (a.last_status === "got_up") return "Got up — OK";
    return "";
  }

  function render(s) {
    last = s;
    const state = s.state || "STOPPED";
    const box = $("state-box");
    box.className = "state-box state-" + (state === "STARTING" ? "stopped" : state.toLowerCase());
    $("state-label").textContent = state === "STARTING" ? "Starting…" : state;
    $("state-note").textContent = s.running ? "" : (NOTES[s.ended_reason] ||
      (s.ended_reason && s.ended_reason.indexOf("error") === 0
        ? "Detection stopped by an error: " + s.ended_reason.slice(7) : ""));

    $("people").textContent = s.people;
    $("down").textContent = s.down_ids.length;

    if (!busy) {  // while Start/Stop is in flight the button and feed keep their state
      const btn = $("toggle-btn");
      btn.textContent = s.running ? "Stop detecting" : "Start detecting";
      btn.className = (s.running ? "stop" : "primary") + " wide";
      setFeed(s.running);
      $("camera-type").disabled = s.running;  // the camera is picked before Start
    }

    const card = $("fall-card");
    if (s.alert) {
      const ids = s.alert.down_ids.map((i) => "P" + i).join(", ");
      $("fall-title").textContent = "FALL DETECTED" + (ids ? " · " + ids : "");
      $("fall-line").textContent = fallLine(s.alert);
      $("ok-btn").disabled = s.alert.sms_in_s === null || s.alert.sms_in_s === undefined;
      card.hidden = false;
    } else {
      card.hidden = true;
    }

    pill("h-fps", "FPS " + (s.running ? s.fps : "—"), null);
    pill("h-camera", s.camera_ok ? "Camera OK" : (s.ended_reason === "camera_lost" ? "Camera lost" : "Camera off"),
      s.camera_ok ? true : s.ended_reason === "camera_lost" ? false : null);
    pill("h-sms", s.sms_configured ? "SMS ready" : "SMS not set up", s.sms_configured);
    pill("h-internet", s.internet_ok ? "Internet OK" : "No internet", s.internet_ok);
    pill("h-run", s.run_started ? "Run started " + hhmm(s.run_started) : "Not running", null);
  }

  async function poll() {
    try {
      const r = await fetch("/api/status", { cache: "no-store" });
      render(await r.json());
      if ($("msg").textContent === LOST) $("msg").textContent = "";
    } catch (e) {
      $("msg").textContent = LOST;
    }
    setTimeout(poll, POLL_MS);
  }

  async function post(url, body) {
    const r = await fetch(url, body === undefined ? { method: "POST" } : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    return r.json();
  }

  $("toggle-btn").addEventListener("click", async () => {
    if (busy || !last) return;
    const btn = $("toggle-btn");
    if (last.running) {
      const pending = last.alert && last.alert.sms_in_s !== null && last.alert.sms_in_s !== undefined;
      if (pending && !confirm("An SMS is waiting. Stopping sends it now. Stop?")) return;
      busy = true;
      btn.disabled = true;
      btn.textContent = "Stopping…";
      setFeed(false);
      try { await post("/api/stop"); } finally { busy = false; btn.disabled = false; }
    } else {
      busy = true;
      btn.disabled = true;
      btn.textContent = "Starting…";
      try { await post("/api/start", { camera_type: $("camera-type").value }); } finally { busy = false; btn.disabled = false; }
    }
  });

  $("ok-btn").addEventListener("click", async () => {
    const r = await post("/api/ok");
    if (r) $("msg").textContent = r.cancelled ? "SMS cancelled." : "Nothing to cancel.";
  });

  $("test-btn").addEventListener("click", async () => {
    if (!confirm("This sends a real SMS to the caregiver")) return;
    const btn = $("test-btn");
    btn.disabled = true;
    $("msg").textContent = "Sending test alert…";
    try {
      const r = await post("/api/test_alert");
      if (r) $("msg").textContent = r.sent ? "Test SMS queued." : "Not sent: SMS is not set up (dry run).";
    } catch (e) {
      $("msg").textContent = "Test alert failed.";
    } finally {
      btn.disabled = false;
    }
  });

  poll();
})();
