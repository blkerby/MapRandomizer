(function () {
    "use strict";

    try {
        const key = "maprando_v113_visitor";
        let id = localStorage.getItem(key);

        if (!id || !/^[a-f0-9]{32}$/.test(id)) {
            const bytes = new Uint8Array(16);
            crypto.getRandomValues(bytes);
            id = Array.from(bytes, b =>
                b.toString(16).padStart(2, "0")
            ).join("");

            localStorage.setItem(key, id);
        }

        const form = document.getElementById("main-form");

        if (form) {
            form.addEventListener("formdata", event => {
                event.formData.set("visitor_id", id);
            });
        }

        fetch("/analytics/visit", {
            method: "POST",
            headers: {
                "Content-Type": "text/plain"
            },
            body: id,
            credentials: "omit",
            keepalive: true
        }).catch(() => {});

    } catch (_) {
        // Analytics must never interfere with gameplay.
    }
})();
