(function () {
  var storageKey = "truthound_docs_lang";

  // Remember selections from the switcher on either language's pages.
  document.addEventListener("click", function (event) {
    var link = event.target.closest("a.md-select__link[hreflang]");
    if (link) {
      try {
        window.localStorage.setItem(storageKey, link.hreflang);
      } catch (_) {
        // The ordinary link still works with storage disabled.
      }
    }
  });

  var path = window.location.pathname;
  if (path !== "/" || document.referrer.startsWith(window.location.origin + "/")) {
    return;
  }

  var stored;
  try {
    stored = window.localStorage.getItem(storageKey);
  } catch (_) {
    return;
  }
  var languages = navigator.languages || [navigator.language || ""];
  var preferred = languages.find(function (value) { return /^(ko|en)(?:-|$)/i.test(value); });
  var browserLang = /^ko/i.test(preferred || "") ? "ko" : "en";
  var lang = stored === "ko" || stored === "en" ? stored : browserLang;
  if (lang === "ko") {
    return;
  }

  window.location.replace("/en/" + window.location.search + window.location.hash);
})();
