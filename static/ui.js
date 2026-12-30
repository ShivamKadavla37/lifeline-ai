/* Shared UI utilities for LifeLine AI */
(function () {
  const THEME_KEY = 'lifeline_theme';

  // Apply persisted theme immediately (also fallback to old 'theme' key)
  function getInitialTheme() {
    const saved = localStorage.getItem(THEME_KEY) || localStorage.getItem('theme');
    if (saved === 'dark' || saved === 'light') return saved;
    return 'light';
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
    localStorage.setItem('theme', theme);
    window.dispatchEvent(new CustomEvent('lifeline:themechange', { detail: { theme } }));
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    applyTheme(current === 'dark' ? 'light' : 'dark');
  }

  function showToast(message, type = 'info') {
    let container = document.getElementById('toastContainer');
    if (!container) {
      container = document.createElement('div');
      container.id = 'toastContainer';
      container.className = 'toast-container';
      document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    const icon = document.createElement('i');
    icon.className =
      type === 'success'
        ? 'fas fa-check-circle'
        : type === 'error'
          ? 'fas fa-exclamation-circle'
          : 'fas fa-info-circle';

    const span = document.createElement('span');
    span.textContent = String(message ?? '');

    toast.append(icon, span);
    container.appendChild(toast);

    requestAnimationFrame(() => toast.classList.add('show'));
    setTimeout(() => {
      toast.classList.remove('show');
      setTimeout(() => toast.remove(), 240);
    }, 3800);
  }

  function initials(name) {
    const clean = String(name || 'G').trim();
    const parts = clean.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
    return clean.slice(0, 2).toUpperCase();
  }

  function formatDateTime(iso) {
    if (!iso) return '-';
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return String(iso);
    return dt.toLocaleString([], {
      year: 'numeric',
      month: 'short',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
    });
  }

  async function fetchSession() {
    try {
      const res = await fetch('/api/v1/auth/me', { credentials: 'same-origin' });
      if (!res.ok) return { authenticated: false, user: null };
      return await res.json();
    } catch {
      return { authenticated: false, user: null };
    }
  }

  function bindDropdowns() {
    document.querySelectorAll('[data-dropdown-toggle]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const wrap = btn.closest('.dropdown');
        if (!wrap) return;
        document.querySelectorAll('.dropdown.open').forEach((d) => {
          if (d !== wrap) d.classList.remove('open');
        });
        wrap.classList.toggle('open');
      });
    });

    document.addEventListener('click', (e) => {
      document.querySelectorAll('.dropdown.open').forEach((d) => {
        if (!d.contains(e.target)) d.classList.remove('open');
      });
    });
  }

  // Run immediately to avoid theme flash
  applyTheme(getInitialTheme());

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-theme-toggle]').forEach((btn) => {
      btn.addEventListener('click', toggleTheme);
    });
    bindDropdowns();
  });

  window.LifeLineUI = {
    applyTheme,
    toggleTheme,
    showToast,
    initials,
    formatDateTime,
    fetchSession,
  };
})();
