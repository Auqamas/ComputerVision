function csrfToken() {
    return document.querySelector('meta[name="csrf-token"]')?.content || "";
}

function withCsrf(formData) {
    if (formData && !formData.has("csrf_token")) {
        formData.append("csrf_token", csrfToken());
    }
    return formData;
}

document.addEventListener("DOMContentLoaded", () => {
    const menuButton = document.getElementById("menu-btn");
    const sidebar = document.getElementById("sidebar");
    if (menuButton && sidebar) {
        menuButton.addEventListener("click", () => sidebar.classList.toggle("open"));
    }

    const signoutOpen = document.getElementById("signout-open");
    const signoutDialog = document.getElementById("signout-dialog");
    if (signoutOpen && signoutDialog) {
        signoutOpen.addEventListener("click", () => signoutDialog.showModal());
        document.getElementById("signout-cancel")?.addEventListener("click", () => signoutDialog.close());
    }

    document.querySelectorAll("[data-toggle-password]").forEach((button) => {
        button.addEventListener("click", () => {
            const input = button.parentElement.querySelector("input");
            const showing = input.type === "text";
            input.type = showing ? "password" : "text";
            button.textContent = showing ? "Show" : "Hide";
        });
    });

    const alertRoot = document.querySelector("[data-alerts]");
    const alertRows = document.getElementById("alert-rows");
    if (alertRoot && alertRows) {
        const cameraId = alertRoot.dataset.cameraId || "";
        const paint = (alerts) => {
            if (!alerts.length) {
                alertRows.innerHTML = '<tr><td colspan="3" class="empty-cell">No breaches logged yet.</td></tr>';
                return;
            }
            alertRows.innerHTML = alerts.map((alert) => `
                <tr>
                    <td>${esc(alert.timestamp)}</td>
                    <td><span class="badge">${esc(alert.issue)}</span></td>
                    <td>${esc(alert.camera)}</td>
                </tr>
            `).join("");
        };
        const refresh = async () => {
            const query = cameraId ? `?camera_id=${encodeURIComponent(cameraId)}` : "";
            const response = await fetch(`/api/alerts${query}`);
            if (response.status === 401) {
                window.location.href = "/login";
                return;
            }
            if (!response.ok) return;
            paint(await response.json());
        };
        setInterval(refresh, 8000);
    }

    const discoverStatus = document.getElementById("discover-status");
    const discoverResults = document.getElementById("discover-results");
    const paintDiscover = (cameras) => {
        if (!discoverResults) return;
        if (!cameras.length) {
            discoverResults.hidden = false;
            discoverResults.innerHTML = '<p class="quiet">No new cameras found.</p>';
            return;
        }
        discoverResults.hidden = false;
        discoverResults.innerHTML = cameras.map((camera) => {
            const fields = Object.entries({
                discover_id: camera.discover_id,
                kind: camera.kind,
                name: camera.name,
                location: camera.location,
                device_index: camera.device_index,
            }).filter(([, value]) => value !== undefined && value !== null && value !== "")
                .map(([key, value]) => `<input type="hidden" name="${esc(key)}" value="${esc(value)}">`)
                .join("");
            const csrfField = `<input type="hidden" name="csrf_token" value="${esc(csrfToken())}">`;
            const action = camera.already_added
                ? '<span class="pill">Already added</span>'
                : `<form method="post" action="/cameras/discover/add">${csrfField}${fields}<button class="btn secondary" type="submit">Add</button></form>`;
            return `
                <article class="discover-card">
                    <div>
                        <strong>${esc(camera.name)}</strong>
                        <p class="quiet">${esc(camera.location || "")} · ${esc(camera.label || camera.kind)}</p>
                        <code>${esc(camera.preview || "")}</code>
                    </div>
                    ${action}
                </article>
            `;
        }).join("");
    };

    document.getElementById("scan-local")?.addEventListener("click", async () => {
        if (discoverStatus) discoverStatus.textContent = "Scanning this computer…";
        try {
            const response = await fetch("/cameras/discover/local", {
                method: "POST",
                headers: { "X-CSRF-Token": csrfToken() },
            });
            const data = await response.json();
            if (discoverStatus) {
                discoverStatus.textContent = data.count
                    ? `Found ${data.count} camera${data.count === 1 ? "" : "s"} on this computer.`
                    : "No webcams responded.";
            }
            paintDiscover(data.cameras || []);
        } catch (error) {
            if (discoverStatus) discoverStatus.textContent = "Could not scan this computer.";
        }
    });

    document.getElementById("network-scan")?.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (discoverStatus) discoverStatus.textContent = "Scanning the kitchen recorder… this can take a minute.";
        try {
            const response = await fetch("/cameras/discover/network", {
                method: "POST",
                headers: { "X-CSRF-Token": csrfToken() },
                body: withCsrf(new FormData(event.target)),
            });
            const data = await response.json();
            if (!data.ok) {
                if (discoverStatus) discoverStatus.textContent = data.message || "Scan failed.";
                paintDiscover([]);
                return;
            }
            if (discoverStatus) {
                discoverStatus.textContent = data.count
                    ? `Found ${data.count} channel${data.count === 1 ? "" : "s"} on that recorder.`
                    : "No open channels found on that address.";
            }
            paintDiscover(data.cameras || []);
        } catch (error) {
            if (discoverStatus) discoverStatus.textContent = "Could not reach the recorder.";
        }
    });

    startLiveStrips();

    const fullscreenButton = document.getElementById("fullscreen-cam");
    const cameraStage = document.getElementById("camera-stage");
    fullscreenButton?.addEventListener("click", async () => {
        if (!cameraStage) return;
        try {
            if (document.fullscreenElement) {
                await document.exitFullscreen();
            } else {
                await cameraStage.requestFullscreen();
            }
        } catch (error) {
            // Browser may block fullscreen without a user gesture failure.
        }
    });

    const monitorGrid = document.getElementById("monitor-grid");
    if (monitorGrid) {
        const cards = Array.from(monitorGrid.querySelectorAll(".monitor-card"));
        const countEl = document.getElementById("monitor-count");
        const emptyEl = document.getElementById("monitor-empty");
        const stationEl = document.getElementById("filter-station");
        const typeEl = document.getElementById("filter-type");
        const layoutEl = document.getElementById("filter-layout");
        const searchEl = document.getElementById("filter-search");
        const showDisabledEl = document.getElementById("filter-show-disabled");
        let preset = "all";

        const applyMonitorFilters = () => {
            const station = (stationEl?.value || "").toLowerCase();
            const type = typeEl?.value || "";
            const needle = (searchEl?.value || "").trim().toLowerCase();
            const showDisabled = !!showDisabledEl?.checked;
            const cols = layoutEl?.value || "3";
            monitorGrid.className = `monitor-grid cols-${cols}`;

            let visible = 0;
            cards.forEach((card) => {
                const enabled = card.dataset.enabled === "1";
                const health = card.dataset.health || "";
                const paused = card.dataset.paused === "1";
                const name = card.dataset.name || "";
                const cardStation = card.dataset.station || "";
                const cardType = card.dataset.type || "";

                let ok = true;
                if (!showDisabled && !enabled) ok = false;
                if (station && cardStation !== station.toLowerCase()) ok = false;
                if (type && cardType !== type) ok = false;
                if (needle && !(name.includes(needle) || cardStation.includes(needle))) ok = false;

                if (preset === "enabled" && !enabled) ok = false;
                if (preset === "online" && !(enabled && health === "online")) ok = false;
                if (preset === "offline" && !(enabled && ["offline", "error", "unknown", "connecting"].includes(health))) ok = false;
                if (preset === "paused" && !paused) ok = false;

                card.hidden = !ok;
                if (ok) visible += 1;
            });

            if (countEl) {
                countEl.textContent = `Showing ${visible} of ${cards.length} camera${cards.length === 1 ? "" : "s"}.`;
            }
            if (emptyEl) emptyEl.hidden = visible > 0;
        };

        document.querySelectorAll("[data-view-preset]").forEach((button) => {
            button.addEventListener("click", () => {
                preset = button.dataset.viewPreset || "all";
                document.querySelectorAll("[data-view-preset]").forEach((btn) => {
                    btn.classList.toggle("active-view", btn === button);
                    btn.classList.toggle("secondary", btn !== button || true);
                });
                button.classList.add("active-view");
                if (preset === "enabled" || preset === "online" || preset === "offline") {
                    if (showDisabledEl) showDisabledEl.checked = false;
                } else if (showDisabledEl && preset === "all") {
                    showDisabledEl.checked = true;
                }
                applyMonitorFilters();
            });
        });

        [stationEl, typeEl, layoutEl, searchEl, showDisabledEl].forEach((el) => {
            el?.addEventListener("input", applyMonitorFilters);
            el?.addEventListener("change", applyMonitorFilters);
        });
        applyMonitorFilters();
    }

    const form = document.getElementById("camera-form");
    if (!form) return;

    const dataNode = document.getElementById("camera-data");
    const cameras = dataNode ? JSON.parse(dataNode.textContent || "[]") : [];
    const title = document.getElementById("form-title");
    const saveButton = document.getElementById("save-camera");
    const testButton = document.getElementById("test-camera");
    const testResult = document.getElementById("test-result");

    const selectedType = () => form.querySelector('input[name="connection_type"]:checked')?.value || "webcam";

    const syncFields = () => {
        const current = selectedType();
        form.querySelectorAll("[data-for]").forEach((group) => {
            const on = group.dataset.for === current;
            group.hidden = !on;
            group.querySelectorAll("input, select").forEach((field) => {
                field.disabled = !on;
            });
        });
    };

    form.querySelectorAll('input[name="connection_type"]').forEach((radio) => {
        radio.addEventListener("change", syncFields);
    });
    syncFields();

    const fill = (camera) => {
        form.camera_id.value = camera.id;
        form.dataset.cameraId = camera.id;
        form.name.value = camera.name || "";
        form.location.value = camera.location || "";
        if (form.owner_id) form.owner_id.value = camera.user_id;
        const radio = form.querySelector(`input[name="connection_type"][value="${camera.connection_type}"]`);
        if (radio) radio.checked = true;
        syncFields();
        if (form.device_index) form.device_index.value = camera.device_index ?? 0;
        if (form.stream_url) form.stream_url.value = camera.stream_url || "";
        if (form.protocol) form.protocol.value = camera.protocol || "rtsp";
        if (form.host) form.host.value = camera.host || "";
        if (form.port) form.port.value = camera.port ?? "";
        if (form.username) form.username.value = camera.username || "";
        if (form.password) {
            form.password.value = "";
            form.password.placeholder = "Saved password stays if this is blank";
        }
        if (form.stream_path) form.stream_path.value = camera.stream_path || "";
        if (form.clear_password) form.clear_password.checked = false;
        form.enabled.checked = !!camera.enabled;
        title.textContent = "Edit camera";
        saveButton.textContent = "Save changes";
        testResult.textContent = "";
        form.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    document.querySelectorAll("[data-edit]").forEach((button) => {
        button.addEventListener("click", () => {
            const camera = cameras.find((item) => String(item.id) === button.dataset.edit);
            if (camera) fill(camera);
        });
    });

    const params = new URLSearchParams(window.location.search);
    const editId = params.get("edit");
    if (editId) {
        const camera = cameras.find((item) => String(item.id) === editId);
        if (camera) fill(camera);
    }

    document.getElementById("reset-form")?.addEventListener("click", () => {
        form.reset();
        form.camera_id.value = "";
        form.dataset.cameraId = "";
        form.querySelector('input[name="connection_type"][value="webcam"]').checked = true;
        syncFields();
        if (form.password) form.password.placeholder = "Camera password";
        title.textContent = "Add another camera";
        saveButton.textContent = "Add camera";
        testResult.textContent = "";
    });

    testButton?.addEventListener("click", async () => {
        testButton.disabled = true;
        testResult.dataset.state = "";
        testResult.textContent = "Checking…";
        try {
            const response = await fetch("/cameras/test", {
                method: "POST",
                headers: { "X-CSRF-Token": csrfToken() },
                body: withCsrf(new FormData(form)),
            });
            const data = await response.json();
            testResult.dataset.state = data.ok ? "ok" : "bad";
            testResult.textContent = data.message || "The camera did not respond.";
        } catch (error) {
            testResult.dataset.state = "bad";
            testResult.textContent = "Could not reach the server.";
        } finally {
            testButton.disabled = false;
        }
    });

});

// Stroke icons for the live strip. Keys match PPE item ids from the API.
const LIVE_ICONS = {
    chefs: '<circle cx="12" cy="8" r="3.2"></circle><path d="M5 19c1.8-3.2 4-4.8 7-4.8S17.2 15.8 19 19"></path>',
    check: '<path d="M5 12.5 9.2 16.7 19 7"></path>',
    alert: '<path d="M12 3.8 20.8 19.2H3.2L12 3.8z"></path><path d="M12 10v4"></path><path d="M12 16.6h.01"></path>',
    clock: '<circle cx="12" cy="12" r="8"></circle><path d="M12 8v4.5l3 2"></path>',
    pause: '<path d="M9 6.5v11M15 6.5v11"></path>',
    x: '<path d="M7 7l10 10M17 7 7 17"></path>',
    net_cap: '<path d="M6.2 14.2c.4-4.6 2.7-7.2 5.8-7.2s5.4 2.6 5.8 7.2"></path><path d="M4.5 14.2h15"></path><path d="M8.2 14.2c.3 2.2 1.8 3.6 3.8 3.6s3.5-1.4 3.8-3.6"></path><path d="M9 11.4h6"></path>',
    gloves: '<path d="M8.2 11.6V8a1.25 1.25 0 0 1 2.5 0v3.6"></path><path d="M10.7 10.6V6.5a1.25 1.25 0 0 1 2.5 0V11"></path><path d="M13.2 11.2V7.6a1.25 1.25 0 0 1 2.5 0V13"></path><path d="M8.2 12.4c-.9.4-1.6 1.2-1.6 2.3V16a2.6 2.6 0 0 0 2.6 2.6h5.2A2.5 2.5 0 0 0 16.8 16l.6-2.6a1.45 1.45 0 0 0-1.4-1.8h-.3"></path>',
    apron: '<path d="M9 4.5h6"></path><path d="M10.2 4.5V7.4"></path><path d="M13.8 4.5V7.4"></path><path d="M7.8 8h8.4l1.3 11.2H6.5L7.8 8z"></path><path d="M7.8 8.4C5.8 9 4.6 10.3 4.3 12.2"></path><path d="M16.2 8.4c2 .6 3.2 1.9 3.5 3.8"></path>',
    face_mask: '<path d="M8.4 11.2C9 8.6 10.3 7.2 12 7.2s3 1.4 3.6 4"></path><path d="M6.8 11.6c0 3.5 2.3 6 5.2 6s5.2-2.5 5.2-6"></path><path d="M6.8 11.6C5.2 12.1 4.2 13.2 4.2 14.5"></path><path d="M17.2 11.6c1.6.5 2.6 1.6 2.6 2.9"></path><path d="M9.2 14h5.6"></path>',
};

function iconSvg(name) {
    if (!Object.hasOwn(LIVE_ICONS, name)) return "";
    return `<svg viewBox="0 0 24 24" aria-hidden="true">${LIVE_ICONS[name]}</svg>`;
}

// Live detection strip: icon and count chips under each camera, fed by /api/cameras/<id>/live.
function liveChip(name, count, title, tone) {
    const cls = tone ? ` ${tone}` : "";
    return `<span class="live-chip${cls}" role="img" aria-label="${esc(`${title}: ${count}`)}" title="${esc(title)}"><span class="live-icon">${iconSvg(name)}</span><span class="live-count">${esc(count)}</span><span class="live-label">${esc(title)}</span></span>`;
}

function liveNote(name, text, tone) {
    const cls = tone ? ` ${tone}` : "";
    return `<span class="live-chip note${cls}"><span class="live-icon">${iconSvg(name)}</span><span class="live-label">${esc(text)}</span></span>`;
}

function renderLiveStrip(root, data) {
    const chips = root.querySelector("[data-live-chips]");
    const people = root.querySelector("[data-live-people]");
    const meta = root.querySelector("[data-live-meta]");
    const compact = root.dataset.liveMode === "compact";
    if (!chips) return;

    if (!data || data.available === false || data.detector?.paused) {
        chips.innerHTML = data?.detector?.paused
            ? liveNote("pause", "Detection paused", "warn")
            : liveNote("clock", data?.reason || "No detection data", "muted");
        if (people) people.hidden = true;
        if (meta) meta.textContent = "";
        return;
    }

    const chefs = data.chefs || {};
    const unchecked = Object.values(data.items || {})
        .filter((item) => item.required && item.supported === false)
        .map((item) => item.label);
    const parts = [];
    parts.push(liveChip("chefs", chefs.total ?? 0, "Chefs in view", chefs.total ? "" : "muted"));
    parts.push(liveChip("check", chefs.compliant ?? 0, unchecked.length ? "Compliant (checked items)" : "Compliant", chefs.compliant ? "good" : "muted"));
    parts.push(liveChip("alert", chefs.violation ?? 0, "Violation", chefs.violation ? "bad" : "muted"));
    if (!compact || chefs.pending) {
        parts.push(liveChip("clock", chefs.pending ?? 0, "Still checking", chefs.pending ? "warn" : "muted"));
    }

    Object.entries(data.items || {}).forEach(([key, item]) => {
        if (!item.enforced && !item.detected && !item.bare) return;
        const seen = item.detected;
        const title = item.enforced
            ? `${item.label}: ${item.worn} worn, ${item.missing} missing${item.bare ? `, ${item.bare} bare` : ""}`
            : `${item.label}: ${seen} detected (not required)`;
        let tone = "muted";
        if (item.missing) tone = "bad";
        else if (item.worn || seen) tone = "good";
        const count = item.enforced ? `${item.worn}/${chefs.total ?? 0}` : seen;
        parts.push(liveChip(key, count, title, tone));
    });

    if (unchecked.length) {
        parts.push(liveNote("alert", `Not checked: ${unchecked.join(", ")}`, "warn"));
    }
    chips.innerHTML = parts.join("");

    if (people) {
        const rows = data.people || [];
        people.hidden = compact || rows.length === 0;
        if (!compact && rows.length) {
            people.innerHTML = rows.map((person) => {
                const items = Object.entries(data.items || {})
                    .filter(([, item]) => item.enforced)
                    .map(([key, item]) => {
                        const state = person.items?.[key];
                        const mark = state === true ? "check" : (person.missing || []).includes(key) ? "x" : "clock";
                        const stateLabel = mark === "check" ? "worn" : mark === "x" ? "missing" : "checking";
                        const label = esc(`${item.label}: ${stateLabel}`);
                        return `<span class="live-item" role="img" aria-label="${label}" title="${label}"><span class="live-icon">${iconSvg(key)}</span><span class="live-icon live-mark ${mark}">${iconSvg(mark)}</span></span>`;
                    }).join("");
                if (person.ready === false) {
                    return `<li class="status-pending">
                        <strong>${esc(person.label)}</strong>
                        <span class="quiet">Checking PPE…</span>
                        <span class="pill live-status">CHECKING</span>
                    </li>`;
                }
                return `<li class="status-${esc(String(person.status).toLowerCase())}">
                    <strong>${esc(person.label)}</strong>
                    <span class="live-items">${items}</span>
                    <span class="pill live-status">${esc(person.status)}</span>
                </li>`;
            }).join("");
        }
    }

    if (meta) {
        meta.textContent = data.updated_at ? `Updated ${data.updated_at}` : "";
    }
}

function startLiveStrips() {
    const strips = Array.from(document.querySelectorAll("[data-live-camera]"));
    if (!strips.length) return;
    let busy = false;
    const tick = async () => {
        if (busy || document.hidden) return;
        busy = true;
        try {
            await Promise.all(strips.map(async (root) => {
                const id = root.dataset.liveCamera;
                try {
                    const response = await fetch(`/api/cameras/${encodeURIComponent(id)}/live`, { cache: "no-store" });
                    if (response.status === 401) {
                        window.location.href = "/login";
                        return;
                    }
                    if (!response.ok) {
                        renderLiveStrip(root, { available: false, reason: `Server error ${response.status}` });
                        return;
                    }
                    renderLiveStrip(root, await response.json());
                } catch (error) {
                    renderLiveStrip(root, { available: false, reason: "Server unreachable" });
                }
            }));
        } finally {
            busy = false;
        }
    };
    tick();
    setInterval(tick, 1000);
}

function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
    }[char]));
}
