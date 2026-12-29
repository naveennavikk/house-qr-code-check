const form = document.querySelector("#fetch-form");
const fromInput = document.querySelector("#from-day");
const toInput = document.querySelector("#to-day");
const ulbSelect = document.querySelector("#ulb");
const ULB_KEY = "qr-check-ulb";
const submitButton = document.querySelector("#submit");
const stopButton = document.querySelector("#stop");
const results = document.querySelector("#results");
const progress = document.querySelector("#progress");
const summary = document.querySelector("#summary");
const filters = document.querySelector("#filters");
const template = document.querySelector("#house-template");

const KIND = { Accepted: "approved", Rejected: "rejected", "Manual review": "manual", Error: "failed" };
const COUNTER = { Accepted: "#n-accepted", Rejected: "#n-rejected", "Manual review": "#n-manual", Error: "#n-error" };
const timer = document.querySelector("#timer");
const elapsedLabel = document.querySelector("#elapsed");
const batchTimes = document.querySelector("#batch-times");
let controller = null;
let activeFilter = "all";
let ticker = null;

const searchForm = document.querySelector("#search-form");
const searchInput = document.querySelector("#house-search");
const searchButton = document.querySelector("#search-button");
const searchBack = document.querySelector("#search-back");
const pager = document.querySelector("#pager");
const pageInput = document.querySelector("#page-number");
const pageCount = document.querySelector("#page-count");
const pageRange = document.querySelector("#page-range");
let query = null; // ULB and dates of the last "Fetch & check"; the page buttons keep using them
let currentPage = 1;
let totalPages = 0;
let searching = false; // the list shows search results instead of a page
let checkedPages = new Map(); // finished pages, shown again without a new check

function startTimer() {
  const started = performance.now();
  batchTimes.replaceChildren();
  timer.classList.remove("hidden");
  elapsedLabel.textContent = "0.0 s";
  ticker = setInterval(() => {
    elapsedLabel.textContent = `${((performance.now() - started) / 1000).toFixed(1)} s`;
  }, 100);
}

function stopTimer(finalSeconds) {
  clearInterval(ticker);
  ticker = null;
  if (finalSeconds !== undefined) elapsedLabel.textContent = `${finalSeconds} s`;
}

function addBatchTime(message) {
  const item = document.createElement("span");
  item.textContent = `${searching ? "Search" : `Page ${currentPage}`} (${message.count} house${message.count === 1 ? "" : "s"}): ${message.seconds} s`;
  batchTimes.append(item);
}

fromInput.value = toInput.value = new Date().toISOString().slice(0, 10);

const ulbSearch = document.querySelector("#ulb-search");
const ulbCount = document.querySelector("#ulb-count");
let allUlbs = [];

const normalize = (text) => String(text).toLowerCase().replace(/\s+/g, " ").trim();

function renderUlbs(keepValue) {
  const words = normalize(ulbSearch.value).split(" ").filter(Boolean);
  const matches = allUlbs.filter((u) => {
    const text = normalize(`${u.name} ${u.appId}`);
    return words.every((w) => text.includes(w));
  });
  const placeholder = new Option(matches.length ? "Select a ULB…" : "No ULB matches the search", "");
  placeholder.disabled = true;
  ulbSelect.replaceChildren(placeholder, ...matches.map((u) => new Option(`${u.name.replace(/\s+/g, " ")} (${u.appId})`, u.appId)));
  if (matches.length === 1) ulbSelect.value = String(matches[0].appId);
  else ulbSelect.value = matches.some((u) => String(u.appId) === keepValue) ? keepValue : "";
  ulbCount.textContent = words.length ? `${matches.length} of ${allUlbs.length} ULBs` : `${allUlbs.length} ULBs`;
  saveUlb();
}

function saveUlb() {
  if (!ulbSelect.value) return;
  try { localStorage.setItem(ULB_KEY, ulbSelect.value); } catch {}
}

async function loadUlbs() {
  try {
    const response = await fetch("/api/ulbs");
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
    allUlbs = payload;
    let saved = null;
    try { saved = localStorage.getItem(ULB_KEY); } catch {}
    renderUlbs(saved);
  } catch (error) {
    ulbSelect.replaceChildren(new Option("Could not load ULBs", ""));
    showError(`Could not load the ULB list: ${error.message}`);
  }
}

ulbSearch.addEventListener("input", () => renderUlbs(ulbSelect.value));
ulbSearch.addEventListener("keydown", (event) => {
  // Enter in the search box picks the first match instead of submitting the form.
  if (event.key !== "Enter") return;
  event.preventDefault();
  if (!ulbSelect.value && ulbSelect.options.length > 1) {
    ulbSelect.selectedIndex = 1;
    saveUlb();
  }
  ulbSelect.focus();
});
ulbSelect.addEventListener("change", saveUlb);
loadUlbs();

function bump(selector) {
  const el = document.querySelector(selector);
  el.textContent = Number(el.textContent) + 1;
}

function resetSummary(total) {
  for (const sel of ["#n-done", ...Object.values(COUNTER)]) document.querySelector(sel).textContent = "0";
  document.querySelector("#n-total").textContent = total;
  summary.classList.remove("hidden");
  filters.classList.remove("hidden");
}

function setImage(img, src, photoUrl) {
  if (src) img.src = src;
  else img.closest("figure").classList.add("empty");
  // The picture is a small preview; clicking it opens the full-size original.
  if (src && photoUrl) {
    const link = img.closest("a");
    link.href = photoUrl;
    link.target = "_blank";
    link.rel = "noopener";
    link.title = "Open the full-size original photo";
  }
}

function addHouse(house) {
  const card = template.content.firstElementChild.cloneNode(true);
  const status = house.status || "Error";
  card.classList.add(KIND[status] || "failed");
  card.dataset.status = status;
  card.style.order = house.index;
  setImage(card.querySelector(".qr-thumb"), house.qrThumb, house.qrPhoto);
  setImage(card.querySelector(".house-thumb"), house.houseThumb, house.housePhoto);
  card.querySelector(".house-id").textContent = `House ID ${house.houseId ?? "—"}`;
  card.querySelector(".house-no").textContent = house.houseNo || "(no house number)";
  card.querySelector(".badge").textContent = status;
  const meta = [`User ${house.userId ?? "—"}`, `Page ${house.page ?? currentPage}`];
  if (house.propertyType) meta.push(house.propertyType);
  if (house.employee) meta.push(house.employee);
  if (house.seconds !== undefined) meta.push(`${house.seconds}s`);
  card.querySelector(".meta").textContent = meta.join(" · ");
  card.querySelector(".remark").textContent =
    house.Remark || (status === "Accepted" ? "Plate matched and inspection passed." : "");
  card.hidden = activeFilter !== "all" && activeFilter !== status;
  results.append(card);
  bump("#n-done");
  if (COUNTER[status]) bump(COUNTER[status]);
}

function showError(message) {
  const card = document.createElement("article");
  card.className = "house-card failed message";
  card.textContent = message;
  results.append(card);
}

filters.addEventListener("click", (event) => {
  const button = event.target.closest(".filter");
  if (!button) return;
  activeFilter = button.dataset.filter;
  filters.querySelectorAll(".filter").forEach((b) => b.classList.toggle("active", b === button));
  results.querySelectorAll(".house-card[data-status]").forEach((card) => {
    card.hidden = activeFilter !== "all" && activeFilter !== card.dataset.status;
  });
});

stopButton.addEventListener("click", () => controller?.abort());

function showPager(start) {
  totalPages = start.totalPages;
  pageCount.textContent = totalPages;
  pageInput.max = totalPages;
  const first = (start.page - 1) * start.pageSize + 1;
  pageRange.textContent = `Showing ${first} to ${first + start.count - 1} of ${start.totalRecords} houses`;
  pager.classList.toggle("hidden", !start.count);
  updatePagerButtons();
}

function updatePagerButtons() {
  pageInput.value = currentPage;
  for (const button of pager.querySelectorAll(".pager-button")) {
    const back = button.dataset.page === "first" || button.dataset.page === "previous";
    button.disabled = back ? currentPage <= 1 : currentPage >= totalPages;
  }
}

function showMessage(message) {
  if (message.type === "start") {
    resetSummary(message.count);
    showPager(message);
    progress.textContent = message.count
      ? `${query.ulbName}: checking page ${message.page} of ${message.totalPages}…`
      : `${query.ulbName}: no houses found for these dates.`;
  } else if (message.type === "house") {
    addHouse(message);
  } else if (message.type === "batch") {
    addBatchTime(message);
  } else if (message.type === "done") {
    stopTimer(message.seconds);
    if (results.childElementCount) progress.textContent = `${query.ulbName}: page ${currentPage} of ${totalPages} checked.`;
  }
}

function setChecking(checking) {
  submitButton.disabled = checking;
  submitButton.textContent = checking ? "Checking…" : "Fetch & check";
  searchButton.disabled = checking;
  stopButton.classList.toggle("hidden", !checking);
}

function selectedQuery() {
  return {
    appId: ulbSelect.value,
    fromDate: fromInput.value,
    toDate: toInput.value,
    ulbName: ulbSelect.selectedOptions[0]?.textContent || "",
  };
}

function clearResults() {
  controller?.abort(); // something else was chosen: stop the old check
  controller = null;
  stopTimer();
  setChecking(false);
  results.replaceChildren();
  batchTimes.replaceChildren();
}

function loadPage(page) {
  clearResults();
  searching = false;
  searchBack.classList.add("hidden");
  currentPage = page;
  updatePagerButtons();
  if (checkedPages.has(page)) {
    checkedPages.get(page).forEach(showMessage);
    return;
  }
  progress.textContent = `Fetching page ${page} for ${query.ulbName} from the house details API…`;
  const params = new URLSearchParams({ appId: query.appId, fromDate: query.fromDate, toDate: query.toDate, page });
  const messages = [];
  streamHouses(`/api/houses/check?${params}`, (message) => {
    messages.push(message);
    showMessage(message);
    if (message.type === "done") checkedPages.set(page, messages);
  });
}

function searchHouses() {
  clearResults();
  searching = true;
  pager.classList.add("hidden");
  searchBack.classList.toggle("hidden", !query);
  searchBack.textContent = `Back to page ${currentPage}`;
  const { appId, fromDate, toDate, ulbName } = selectedQuery();
  progress.textContent = `Searching all houses of ${ulbName}…`;
  let missing = [];
  streamHouses(`/api/houses/search?${new URLSearchParams({ appId, fromDate, toDate, ids: searchInput.value })}`, (message) => {
    if (message.type === "search") {
      progress.textContent = `Searching all houses of ${ulbName}: ${message.searched} of ${message.total}…`;
    } else if (message.type === "start") {
      missing = message.missing;
      if (message.count) {
        resetSummary(message.count);
        progress.textContent = `Found ${message.count} house${message.count === 1 ? "" : "s"}. Checking…`;
      }
    } else if (message.type === "house") {
      addHouse(message);
    } else if (message.type === "batch") {
      addBatchTime(message);
    } else if (message.type === "done") {
      const found = results.childElementCount;
      const notFound = missing.length ? `Not found for ${ulbName} between these dates: ${missing.join(", ")}.` : "";
      progress.textContent = `${found ? `${found} house${found === 1 ? "" : "s"} found and checked. ` : ""}${notFound}`.trim();
    }
  });
}

async function streamHouses(url, onMessage) {
  const run = (controller = new AbortController());
  setChecking(true);
  summary.classList.add("hidden");
  filters.classList.add("hidden");
  startTimer();
  try {
    const response = await fetch(url, { signal: run.signal });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(typeof payload.detail === "string" ? payload.detail : `Request failed (${response.status})`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (run !== controller) return;
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        if (!line) continue;
        const message = JSON.parse(line);
        if (message.type === "error") throw new Error(message.detail);
        onMessage(message);
      }
    }
  } catch (error) {
    if (run !== controller) return; // replaced by another page or search
    if (error.name === "AbortError") progress.textContent = "Stopped.";
    else {
      progress.textContent = "";
      showError(`Could not check houses: ${error.message}`);
    }
  } finally {
    if (run === controller) {
      stopTimer();
      setChecking(false);
      controller = null;
    }
  }
}

function goToPage(page) {
  if (!query || !totalPages) return;
  const target = Math.min(Math.max(Math.trunc(page) || currentPage, 1), totalPages);
  pageInput.value = target;
  if (target === currentPage && (controller || checkedPages.has(target))) return;
  loadPage(target);
  form.scrollIntoView({ block: "start" });
}

pager.addEventListener("click", (event) => {
  const button = event.target.closest(".pager-button");
  if (!button) return;
  goToPage({ first: 1, previous: currentPage - 1, next: currentPage + 1, last: totalPages }[button.dataset.page]);
});
pageInput.addEventListener("change", () => goToPage(Number(pageInput.value)));

form.addEventListener("submit", (event) => {
  event.preventDefault();
  query = selectedQuery();
  checkedPages = new Map();
  totalPages = 0;
  pager.classList.add("hidden");
  loadPage(1);
});

searchForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (form.reportValidity()) searchHouses(); // the search needs a ULB and dates too
});
searchBack.addEventListener("click", () => loadPage(currentPage));
