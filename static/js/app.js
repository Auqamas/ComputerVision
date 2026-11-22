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

function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
    }[char]));
}
