import { escapeHtml, formatRelativeTime, formatExpiresIn } from "../formatters.js";
import { icons } from "../icons.js";

export class ServerListComponent {
  constructor(containerEl, onSelectServer, onDeleteServer = null) {
    this.containerEl = containerEl;
    this.onSelectServer = onSelectServer;
    this.onDeleteServer = onDeleteServer;
    this.servers = [];
    this.activeRoomId = null;
    this.searchQuery = "";
    this.currentFilter = "all"; // all, online, offline, active
    this.cardMap = new Map(); // roomId -> { el, refs, prev }

    // Delegated click listener bound once so WebSocket updates never drop clicks
    if (this.containerEl) {
      this.containerEl.addEventListener("click", (e) => {
        const deleteBtn = e.target.closest(".server-card-delete-btn");
        if (deleteBtn) {
          e.stopPropagation();
          const roomId = deleteBtn.dataset.deleteRoom;
          if (roomId && this.onDeleteServer) {
            const s = this.servers.find((srv) => srv.roomId === roomId);
            this.onDeleteServer(s || { roomId });
          }
          return;
        }

        const card = e.target.closest(".server-card");
        if (card) {
          const roomId = card.dataset.roomId;
          if (roomId && this.onSelectServer) {
            this.onSelectServer(roomId);
          }
        }
      });
    }
  }

  setServers(servers, activeRoomId = null) {
    this.servers = Array.isArray(servers) ? servers.slice(0, 50) : [];
    if (activeRoomId !== null && activeRoomId !== undefined) {
      this.activeRoomId = activeRoomId;
    }
    this.render();
  }

  setActiveRoom(roomId) {
    if (this.activeRoomId === roomId) return;
    this.activeRoomId = roomId;
    if (this.cardMap.size > 0) {
      for (const [rid, entry] of this.cardMap.entries()) {
        const isSelected = rid === roomId;
        if (entry.prev.selected !== isSelected) {
          entry.prev.selected = isSelected;
          entry.el.classList.toggle("active", isSelected);
        }
      }
      return;
    }
    this.render();
  }

  setSearchQuery(query) {
    this.searchQuery = (query || "").trim().toLowerCase();
    this.render();
  }

  setFilter(filter) {
    this.currentFilter = filter;
    this.render();
  }

  getFilteredServers() {
    const list = this.servers.filter((s) => {
      // Status filter
      if (this.currentFilter === "online" && !s.online) return false;
      if (this.currentFilter === "offline" && s.online) return false;
      if (this.currentFilter === "active" && (!s.activeJobs || s.activeJobs <= 0)) return false;

      // Search filter
      if (this.searchQuery) {
        const name = (s.name || "").toLowerCase();
        const room = (s.roomId || "").toLowerCase();
        const env = (s.environment || "").toLowerCase();
        return name.includes(this.searchQuery) || room.includes(this.searchQuery) || env.includes(this.searchQuery);
      }
      return true;
    });

    // 100% Stable sort: online first, then by firstSeen (creation order) so cards NEVER jump
    list.sort((a, b) => {
      if (a.online && !b.online) return -1;
      if (!a.online && b.online) return 1;
      if (a.online) {
        return (a.firstSeen || 0) - (b.firstSeen || 0) || String(a.roomId).localeCompare(String(b.roomId));
      }
      return (b.lastActive || 0) - (a.lastActive || 0);
    });

    return list.slice(0, 50);
  }

  createCardEntry(roomId) {
    const el = document.createElement("div");
    el.className = "server-card";
    el.dataset.roomId = roomId;

    const header = document.createElement("div");
    header.className = "server-card-header";

    const nameGroup = document.createElement("div");
    nameGroup.className = "server-name-group";

    const dotEl = document.createElement("span");
    dotEl.className = "pulse-dot offline";

    const nameEl = document.createElement("span");
    nameEl.className = "server-name";

    nameGroup.appendChild(dotEl);
    nameGroup.appendChild(nameEl);

    const rightControls = document.createElement("div");
    rightControls.style.cssText = "display: flex; align-items: center; gap: 6px;";

    const envEl = document.createElement("span");
    envEl.className = "env-tag";

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "server-card-delete-btn";
    deleteBtn.type = "button";
    deleteBtn.dataset.deleteRoom = roomId;
    deleteBtn.title = "Remove server from tracking";
    deleteBtn.innerHTML = icons.trash("icon-sm");

    rightControls.appendChild(envEl);
    rightControls.appendChild(deleteBtn);

    header.appendChild(nameGroup);
    header.appendChild(rightControls);

    const metaRow1 = document.createElement("div");
    metaRow1.className = "server-meta-row";

    const roomIdEl = document.createElement("span");
    roomIdEl.className = "room-id-tag";
    roomIdEl.title = `Room ID: ${roomId}`;
    roomIdEl.textContent = roomId;

    const badgeEl = document.createElement("span");
    badgeEl.className = "stat-chip";
    badgeEl.style.cssText =
      "padding: 1px 6px; font-size: 9.5px; background: rgba(56,189,248,0.15); color: var(--src-color); border-color: rgba(56,189,248,0.35);";

    metaRow1.appendChild(roomIdEl);

    const metaRow2 = document.createElement("div");
    metaRow2.className = "server-meta-row";
    metaRow2.style.marginTop = "6px";

    const statusEl = document.createElement("span");
    statusEl.className = "server-status-text offline";

    const expiryEl = document.createElement("span");
    expiryEl.className = "server-expiry-text";
    expiryEl.title = "Server will be automatically removed 12 hours after disconnecting";

    metaRow2.appendChild(statusEl);

    el.appendChild(header);
    el.appendChild(metaRow1);
    el.appendChild(metaRow2);

    return {
      el,
      refs: { dotEl, nameEl, envEl, deleteBtn, metaRow1, badgeEl, metaRow2, statusEl, expiryEl },
      prev: {
        selected: null,
        isOnline: null,
        displayName: null,
        envClass: null,
        envLabel: null,
        activeJobs: null,
        statusText: null,
        expiresInText: null,
        urgent: null,
      },
    };
  }

  updateCardEntry(entry, server) {
    const { el, refs, prev } = entry;
    const isSelected = this.activeRoomId === server.roomId;
    const envLabel = server.environment || "Colab";
    const envClass = envLabel.toLowerCase().replace(/[^a-z0-9_-]/g, "");
    const isOnline = Boolean(server.online);
    const displayName = server.name || server.roomId;
    const activeJobs = Number(server.activeJobs || 0);
    const statusText = isOnline ? "Online" : `Off: ${formatRelativeTime(server.lastActive)}`;
    const expiresInText = !isOnline && server.expiresInMs ? formatExpiresIn(server.expiresInMs) : "";
    const urgent = Boolean(expiresInText && server.expiresInMs < 3600000);

    if (prev.selected !== isSelected) {
      prev.selected = isSelected;
      el.classList.toggle("active", isSelected);
    }

    if (prev.isOnline !== isOnline) {
      prev.isOnline = isOnline;
      refs.dotEl.className = `pulse-dot ${isOnline ? "online" : "offline"}`;
      refs.statusEl.className = `server-status-text ${isOnline ? "online" : "offline"}`;
    }

    if (prev.displayName !== displayName) {
      prev.displayName = displayName;
      refs.nameEl.textContent = displayName;
      refs.nameEl.title = displayName;
    }

    if (prev.envClass !== envClass || prev.envLabel !== envLabel) {
      prev.envClass = envClass;
      prev.envLabel = envLabel;
      refs.envEl.className = `env-tag ${envClass}`;
      refs.envEl.textContent = envLabel;
    }

    if (prev.activeJobs !== activeJobs) {
      prev.activeJobs = activeJobs;
      if (activeJobs > 0) {
        refs.badgeEl.innerHTML = `${icons.zap("icon-sm")} ${activeJobs} active`;
        if (refs.badgeEl.parentNode !== refs.metaRow1) {
          refs.metaRow1.appendChild(refs.badgeEl);
        }
      } else if (refs.badgeEl.parentNode === refs.metaRow1) {
        refs.metaRow1.removeChild(refs.badgeEl);
      }
    }

    if (prev.statusText !== statusText) {
      prev.statusText = statusText;
      refs.statusEl.textContent = statusText;
    }

    if (prev.expiresInText !== expiresInText || prev.urgent !== urgent) {
      prev.expiresInText = expiresInText;
      prev.urgent = urgent;
      if (expiresInText) {
        refs.expiryEl.className = `server-expiry-text ${urgent ? "urgent" : ""}`;
        refs.expiryEl.textContent = expiresInText;
        if (refs.expiryEl.parentNode !== refs.metaRow2) {
          refs.metaRow2.appendChild(refs.expiryEl);
        }
      } else if (refs.expiryEl.parentNode === refs.metaRow2) {
        refs.metaRow2.removeChild(refs.expiryEl);
      }
    }
  }

  render() {
    if (!this.containerEl) return;
    const filtered = this.getFilteredServers();

    if (filtered.length === 0) {
      this.cardMap.clear();
      const emptyKey = this.servers.length === 0 ? "empty" : "no-match";
      if (this.containerEl.dataset.emptyState !== emptyKey || !this.containerEl.querySelector(".empty-state-box")) {
        this.containerEl.dataset.emptyState = emptyKey;
        this.containerEl.innerHTML = `
          <div class="empty-state-box">
            <div class="empty-state-icon">
              ${icons.server("icon-lg")}
            </div>
            <div style="font-weight: 700; font-size: 13px; margin-bottom: 4px; color: var(--text);">
              ${this.servers.length === 0 ? "No Active Servers" : "No Matching Servers"}
            </div>
            <div style="font-size: 11px; color: var(--muted); line-height: 1.4;">
              ${this.servers.length === 0 ? "Start a Colab or Kaggle server launcher to begin tracking." : "Try changing your search query or filter."}
            </div>
          </div>
        `;
      }
      return;
    }

    // Clear empty state if transitioning from empty -> populated
    if (this.containerEl.dataset.emptyState) {
      delete this.containerEl.dataset.emptyState;
    }
    const emptyBox = this.containerEl.querySelector(".empty-state-box");
    if (emptyBox) {
      emptyBox.remove();
    }

    const filteredIds = new Set(filtered.map((s) => s.roomId));

    // Remove cards that are no longer in the filtered list
    for (const [roomId, entry] of this.cardMap.entries()) {
      if (!filteredIds.has(roomId)) {
        if (entry.el.parentNode === this.containerEl) {
          this.containerEl.removeChild(entry.el);
        }
        this.cardMap.delete(roomId);
      }
    }

    // Remove any stray non-card children (e.g. initial HTML loading box)
    for (const child of Array.from(this.containerEl.children)) {
      if (!child.classList.contains("server-card")) {
        this.containerEl.removeChild(child);
      }
    }

    // Reuse existing card DOM nodes in-place and preserve stable order
    filtered.forEach((server, idx) => {
      let entry = this.cardMap.get(server.roomId);
      if (!entry) {
        entry = this.createCardEntry(server.roomId);
        this.cardMap.set(server.roomId, entry);
      }
      this.updateCardEntry(entry, server);

      const currentAtIdx = this.containerEl.children[idx];
      if (currentAtIdx !== entry.el) {
        this.containerEl.insertBefore(entry.el, currentAtIdx || null);
      }
    });
  }
}
