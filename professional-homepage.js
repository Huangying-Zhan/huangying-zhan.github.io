(function () {
  document.documentElement.classList.add("professional-enhanced");
  // Use native anchors so scroll-padding clears the fixed header.
  if (window.jQuery) {
    window.jQuery(function ($) {
      var nav = $("#site-nav");
      nav.find('a[href^="/#"]').off("click.smoothscroll").on("click", function () {
        nav.children("button.close").trigger("click");
      });
    });
  }
  function loadScholarStats() {
    fetch("/scholar-stats.json", {cache: "no-cache"})
    .then(function (response) { if (response.ok) return response.json(); })
    .then(function (stats) {
      if (!stats) return;
      document.querySelectorAll("[data-scholar-count]").forEach(function (element) {
        var key = element.dataset.scholarCount, count = stats[key];
        if (!Number.isSafeInteger(count) || count < 0) return;
        var step = key === "papers" ? 10 : 100;
        var label = count < step ? String(count) : (Math.floor(count / step) * step).toLocaleString("en-US") + "+";
        element.textContent = label;
      });
    }).catch(function () { /* Keep the static snapshot when offline. */ });
  }
  loadScholarStats();
  document.addEventListener("visibilitychange", function () {
    if (!document.hidden) loadScholarStats();
  });

  var hero = document.querySelector(".home-hero");
  if (hero && !hero.querySelector(".hero-actions")) {
    var actions = document.createElement("div");
    actions.className = "hero-actions";
    actions.innerHTML = [
      '<a class="hero-action" href="mailto:zhanhuangying.work@gmail.com">Email</a>',
      '<a class="hero-action" href="https://scholar.google.com/citations?user=Hss1cmcAAAAJ&hl=en">Google Scholar</a>',
      '<a class="hero-action" href="https://github.com/Huangying-Zhan">GitHub</a>',
      '<a class="hero-action" href="#rd-projects">Selected Work</a>'
    ].join("");
    hero.appendChild(actions);
  }

  var authorContent = document.querySelector(".author__content");
  if (authorContent && !document.querySelector(".profile-badges")) {
    var badges = document.createElement("div");
    badges.className = "profile-badges";
    badges.innerHTML = [
      '<div class="profile-badge">Spatial Intelligence</div>',
      '<div class="profile-badge">3D Vision / XR</div>',
      '<div class="profile-badge">Neural Rendering</div>'
    ].join("");
    authorContent.insertAdjacentElement("afterend", badges);
  }

  var newsCard = document.querySelector(".home-news-card");
  var newsTitle = newsCard && newsCard.querySelector(":scope > p");
  var newsItems = newsCard ? newsCard.querySelectorAll(".news-item") : [];
  if (newsCard && newsTitle && newsItems.length && !newsCard.querySelector(".news-tools")) {
    var now = new Date();
    var month = now.getFullYear() * 12 + now.getMonth();
    var recent = Array.from(newsItems).filter(function (item) {
      var stamp = item.querySelector(".news-date").textContent.match(/\[(\d{4})\.(\d{2})\]/);
      if (!stamp) return false;
      var age = month - (Number(stamp[1]) * 12 + Number(stamp[2]) - 1);
      return age >= 0 && age < 6;
    });
    var visible = new Set(recent.concat(Array.from(newsItems).slice(0, 3)));
    var tools = document.createElement("span");
    tools.className = "news-tools";
    tools.innerHTML =
      '<button class="news-toggle" type="button" aria-expanded="false">Expand</button>';
    newsTitle.appendChild(tools);

    var toggle = tools.querySelector(".news-toggle");
    function renderNews(expanded) {
      newsItems.forEach(function (item) {
        item.hidden = !expanded && !visible.has(item);
      });
      newsCard.classList.toggle("is-expanded", expanded);
      toggle.setAttribute("aria-expanded", String(expanded));
      toggle.textContent = expanded ? "Collapse" : "Expand";
    }
    renderNews(false);
    newsCard.classList.add("news-ready");
    toggle.addEventListener("click", function () {
      renderNews(toggle.getAttribute("aria-expanded") !== "true");
    });
  }

})();
