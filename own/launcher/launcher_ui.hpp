// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Pure Win32 GUI Launcher (C++20, Common Controls v6, Dark Mode, Per-Monitor DPI, zero external DLLs).
#pragma once

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>
#include <dwmapi.h>
#include <shlobj.h>
#include <uxtheme.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "env_detector.hpp"
#include "launcher_config.hpp"
#include "log_engine.hpp"
#include "process_monitor.hpp"

namespace archi::launcher {

namespace ui {

constexpr UINT WM_APP_LOG_READY   = WM_APP + 10;
constexpr UINT WM_APP_PROC_EXITED = WM_APP + 11;
constexpr UINT WM_APP_HEALTH_DATA = WM_APP + 12;

constexpr UINT_PTR TIMER_TAIL_LOG = 1;
constexpr UINT_PTR TIMER_SMOKE_EXIT = 2;

enum ControlId : int {
    IDC_BTN_START = 1001,
    IDC_BTN_STOP,
    IDC_BTN_BUILD,
    IDC_BTN_RESCAN,
    IDC_BTN_THEME,
    IDC_LBL_STATUS,
    IDC_LBL_METRICS,
    IDC_LBL_ENV,

    IDC_CMB_PROFILE = 1101,
    IDC_BTN_OPEN_CFG,
    IDC_BTN_SAVE_CFG,
    IDC_EDT_HOST,
    IDC_EDT_PORT,
    IDC_CMB_CTX,
    IDC_EDT_KEEPWARM,
    IDC_EDT_PACK,
    IDC_BTN_BROWSE_PACK,

    IDC_CHK_LG_EN = 1201,
    IDC_CMB_LG_MODE,

    IDC_CHK_CV_EN = 1301,
    IDC_EDT_CV_PATH,
    IDC_BTN_BROWSE_CV,
    IDC_EDT_CV_SCALE,
    IDC_CMB_CV_MODE,
    IDC_CMB_CV_DIR,

    IDC_CMB_PRESET = 1401,
    IDC_CHK_AUTO_START,
    IDC_PRG_BUILD,
    IDC_LBL_TOOLCHAIN,

    IDC_CHK_FILTER_KW = 1501,
    IDC_CHK_AUTOSCROLL,
    IDC_LBL_KW_COUNT,
    IDC_BTN_SAVE_LOG,
    IDC_BTN_CLEAR_LOG,
    IDC_EDT_LOG,
};

struct ThemePalette {
    bool dark = true;
    COLORREF bg = RGB(28, 30, 36);
    COLORREF surface = RGB(38, 41, 50);
    COLORREF log_bg = RGB(18, 20, 24);
    COLORREF text = RGB(236, 240, 246);
    COLORREF muted = RGB(156, 166, 182);
    COLORREF ok = RGB(82, 209, 132);
    COLORREF warn = RGB(242, 184, 75);
    COLORREF err = RGB(240, 98, 98);
    HBRUSH br_bg = nullptr;
    HBRUSH br_surface = nullptr;
    HBRUSH br_log = nullptr;

    void init(bool is_dark) {
        cleanup();
        dark = is_dark;
        if (dark) {
            bg = RGB(28, 30, 36);
            surface = RGB(38, 41, 50);
            log_bg = RGB(18, 20, 24);
            text = RGB(236, 240, 246);
            muted = RGB(156, 166, 182);
            ok = RGB(82, 209, 132);
            warn = RGB(242, 184, 75);
            err = RGB(240, 98, 98);
        } else {
            bg = RGB(245, 247, 250);
            surface = RGB(255, 255, 255);
            log_bg = RGB(250, 251, 253);
            text = RGB(24, 28, 36);
            muted = RGB(96, 106, 122);
            ok = RGB(22, 132, 68);
            warn = RGB(176, 114, 14);
            err = RGB(188, 38, 38);
        }
        br_bg = ::CreateSolidBrush(bg);
        br_surface = ::CreateSolidBrush(surface);
        br_log = ::CreateSolidBrush(log_bg);
    }

    void cleanup() {
        if (br_bg) { ::DeleteObject(br_bg); br_bg = nullptr; }
        if (br_surface) { ::DeleteObject(br_surface); br_surface = nullptr; }
        if (br_log) { ::DeleteObject(br_log); br_log = nullptr; }
    }
};

inline bool detect_system_dark_mode() {
    DWORD val = 1;
    DWORD sz = sizeof(val);
    if (::RegGetValueW(HKEY_CURRENT_USER,
                       L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                       L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &val, &sz) == ERROR_SUCCESS) {
        return val == 0;
    }
    return true;
}

inline void apply_titlebar_dark(HWND hwnd, bool dark) {
    BOOL d = dark ? TRUE : FALSE;
    // Attribute 20 (Win10 2004+ / Win11) and fallback 19
    if (FAILED(::DwmSetWindowAttribute(hwnd, 20, &d, sizeof(d)))) {
        ::DwmSetWindowAttribute(hwnd, 19, &d, sizeof(d));
    }
}

class LauncherWindow {
public:
    explicit LauncherWindow(fs::path root_dir, fs::path initial_config = {}, int smoke_exit_ms = 0)
        : root_dir_(std::move(root_dir)),
          initial_config_(std::move(initial_config)),
          smoke_exit_ms_(smoke_exit_ms) {}

    ~LauncherWindow() {
        stop_health_poller();
        proc_.stop(5000);
        if (font_ui_) ::DeleteObject(font_ui_);
        if (font_bold_) ::DeleteObject(font_bold_);
        if (font_mono_) ::DeleteObject(font_mono_);
        theme_.cleanup();
    }

    int run(HINSTANCE hInst, int nCmdShow) {
        INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS | ICC_BAR_CLASSES};
        ::InitCommonControlsEx(&icc);

        const wchar_t* cls_name = L"ArcHitectureLauncherMainWnd";
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.lpfnWndProc = &LauncherWindow::wnd_proc;
        wc.hInstance = hInst;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hIcon = ::LoadIconW(nullptr, IDI_APPLICATION);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = cls_name;
        ::RegisterClassExW(&wc);

        int w = 980, h = 760;
        hwnd_ = ::CreateWindowExW(
            0, cls_name,
            L"ArcHitecture Launcher v1 (C++20 / Win32 / Zero External DLLs)",
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            CW_USEDEFAULT, CW_USEDEFAULT, w, h,
            nullptr, nullptr, hInst, this);
        if (!hwnd_) return 1;

        ::ShowWindow(hwnd_, smoke_exit_ms_ > 0 ? SW_HIDE : nCmdShow);
        ::UpdateWindow(hwnd_);

        MSG msg{};
        while (::GetMessageW(&msg, nullptr, 0, 0) > 0) {
            if (!::IsDialogMessageW(hwnd_, &msg)) {
                ::TranslateMessage(&msg);
                ::DispatchMessageW(&msg);
            }
        }
        return static_cast<int>(msg.wParam);
    }

private:
    enum class RunMode { Idle, ServerRunning, Building };

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        LauncherWindow* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = reinterpret_cast<LauncherWindow*>(cs->lpCreateParams);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->hwnd_ = hwnd;
        } else {
            self = reinterpret_cast<LauncherWindow*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        if (self) return self->handle_message(msg, wp, lp);
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    int dp(int px) const { return ::MulDiv(px, dpi_, 96); }

    void create_fonts() {
        if (font_ui_) ::DeleteObject(font_ui_);
        if (font_bold_) ::DeleteObject(font_bold_);
        if (font_mono_) ::DeleteObject(font_mono_);
        font_ui_ = ::CreateFontW(-dp(13), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                 DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                 CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        font_bold_ = ::CreateFontW(-dp(14), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        font_mono_ = ::CreateFontW(-dp(12), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    }

    HWND mk_ctrl(const wchar_t* cls, const wchar_t* text, DWORD style, int id, DWORD ex_style = 0) {
        HWND c = ::CreateWindowExW(ex_style, cls, text, style | WS_CHILD | WS_VISIBLE,
                                   0, 0, 10, 10, hwnd_,
                                   reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                   ::GetModuleHandleW(nullptr), nullptr);
        if (c && font_ui_) ::SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(font_ui_), FALSE);
        return c;
    }

    void build_controls() {
        dpi_ = static_cast<int>(::GetDpiForWindow(hwnd_));
        if (dpi_ <= 0) dpi_ = 96;
        create_fonts();
        theme_.init(detect_system_dark_mode());
        apply_titlebar_dark(hwnd_, theme_.dark);

        // Top controls
        btn_start_  = mk_ctrl(L"BUTTON", L"▶ サーバー起動", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_START);
        btn_stop_   = mk_ctrl(L"BUTTON", L"■ 停止", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_STOP);
        btn_build_  = mk_ctrl(L"BUTTON", L"⚙ ビルド実行", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_BUILD);
        btn_rescan_ = mk_ctrl(L"BUTTON", L"↻ 環境再検出", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_RESCAN);
        btn_theme_  = mk_ctrl(L"BUTTON", theme_.dark ? L"☀ ライト" : L"🌙 ダーク", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_THEME);

        lbl_status_  = mk_ctrl(L"STATIC", L"状態: 停止中", SS_LEFT | SS_NOPREFIX, IDC_LBL_STATUS);
        ::SendMessageW(lbl_status_, WM_SETFONT, reinterpret_cast<WPARAM>(font_bold_), FALSE);
        lbl_metrics_ = mk_ctrl(L"STATIC", L"API: 未起動 | slots: - | VRAM: - | R3: OFF | R2: OFF", SS_LEFT | SS_NOPREFIX, IDC_LBL_METRICS);
        lbl_env_     = mk_ctrl(L"STATIC", L"環境診断中...", SS_LEFT | SS_NOPREFIX, IDC_LBL_ENV);

        // Group 1: Basic settings
        grp_basic_ = mk_ctrl(L"BUTTON", L"基本設定・プロファイル (.bat / JSON 完全互換)", BS_GROUPBOX, 0);
        lbl_prof_ = mk_ctrl(L"STATIC", L"設定 JSON:", SS_LEFT, 0);
        cmb_profile_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, IDC_CMB_PROFILE);
        btn_open_cfg_ = mk_ctrl(L"BUTTON", L"開く...", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_OPEN_CFG);
        btn_save_cfg_ = mk_ctrl(L"BUTTON", L"設定保存", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_SAVE_CFG);

        lbl_host_ = mk_ctrl(L"STATIC", L"Bind IP:", SS_LEFT, 0);
        edt_host_ = mk_ctrl(L"EDIT", L"127.0.0.1", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_HOST, WS_EX_CLIENTEDGE);
        lbl_port_ = mk_ctrl(L"STATIC", L"Port:", SS_LEFT, 0);
        edt_port_ = mk_ctrl(L"EDIT", L"8080", ES_AUTOHSCROLL | ES_NUMBER | WS_TABSTOP, IDC_EDT_PORT, WS_EX_CLIENTEDGE);
        lbl_ctx_  = mk_ctrl(L"STATIC", L"コンテキスト長:", SS_LEFT, 0);
        cmb_ctx_  = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, IDC_CMB_CTX);
        for (const wchar_t* c : {L"32768", L"65536", L"131072", L"196608", L"262144"}) {
            ::SendMessageW(cmb_ctx_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
        }
        lbl_kw_s_ = mk_ctrl(L"STATIC", L"keepwarm(秒):", SS_LEFT, 0);
        edt_kw_s_ = mk_ctrl(L"EDIT", L"25", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_KEEPWARM, WS_EX_CLIENTEDGE);

        lbl_pack_ = mk_ctrl(L"STATIC", L"モデルパック:", SS_LEFT, 0);
        edt_pack_ = mk_ctrl(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_PACK, WS_EX_CLIENTEDGE);
        btn_pack_ = mk_ctrl(L"BUTTON", L"参照...", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_BROWSE_PACK);

        // Group 2: Runtime controls (R3 Language Guard + R2 Control Vector, both default OFF)
        grp_rt_ = mk_ctrl(L"BUTTON", L"ランタイム制御オプション (R3 日本語補正 / R2 Control Vector — いずれも既定 OFF)", BS_GROUPBOX, 0);
        chk_lg_en_ = mk_ctrl(L"BUTTON", L"R3 日本語補正 (Language Guard)", BS_AUTOCHECKBOX | WS_TABSTOP, IDC_CHK_LG_EN);
        lbl_lg_mode_ = mk_ctrl(L"STATIC", L"モード:", SS_LEFT, 0);
        cmb_lg_mode_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_LG_MODE);
        for (const wchar_t* m : {L"off", L"auto", L"ja"}) {
            ::SendMessageW(cmb_lg_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(m));
        }

        chk_cv_en_ = mk_ctrl(L"BUTTON", L"R2 Control Vector", BS_AUTOCHECKBOX | WS_TABSTOP, IDC_CHK_CV_EN);
        lbl_cv_path_ = mk_ctrl(L"STATIC", L"GGUF:", SS_LEFT, 0);
        edt_cv_path_ = mk_ctrl(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_CV_PATH, WS_EX_CLIENTEDGE);
        btn_cv_browse_ = mk_ctrl(L"BUTTON", L"参照...", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_BROWSE_CV);
        lbl_cv_scale_ = mk_ctrl(L"STATIC", L"scale:", SS_LEFT, 0);
        edt_cv_scale_ = mk_ctrl(L"EDIT", L"1.0", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_CV_SCALE, WS_EX_CLIENTEDGE);
        cmb_cv_mode_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_CV_MODE);
        ::SendMessageW(cmb_cv_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"project"));
        ::SendMessageW(cmb_cv_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"add"));
        cmb_cv_dir_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_CV_DIR);
        ::SendMessageW(cmb_cv_dir_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"per-layer"));
        ::SendMessageW(cmb_cv_dir_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"shared"));

        // Group 3: Build & Toolchain
        grp_build_ = mk_ctrl(L"BUTTON", L"未ビルド検出・オフラインビルド (oneAPI / CMake / Ninja)", BS_GROUPBOX, 0);
        lbl_preset_ = mk_ctrl(L"STATIC", L"プリセット:", SS_LEFT, 0);
        cmb_preset_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_PRESET);
        ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(build_preset_label(BuildPreset::Zen5B70Release).c_str()));
        ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(build_preset_label(BuildPreset::Zen5B70WithTests).c_str()));
        ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(build_preset_label(BuildPreset::CpuOnlyTools).c_str()));
        ::SendMessageW(cmb_preset_, CB_SETCURSEL, 0, 0);
        chk_auto_start_ = mk_ctrl(L"BUTTON", L"ビルド完了後に自動起動", BS_AUTOCHECKBOX | WS_TABSTOP, IDC_CHK_AUTO_START);
        prg_build_ = mk_ctrl(PROGRESS_CLASSW, L"", PBS_SMOOTH, IDC_PRG_BUILD);
        ::SendMessageW(prg_build_, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
        lbl_toolchain_ = mk_ctrl(L"STATIC", L"ツールチェーン確認中...", SS_LEFT | SS_NOPREFIX, IDC_LBL_TOOLCHAIN);

        // Log viewer toolbar & box
        chk_filter_kw_ = mk_ctrl(L"BUTTON", L"keepwarm 定期ログを除外 (既定 ON)", BS_AUTOCHECKBOX | WS_TABSTOP, IDC_CHK_FILTER_KW);
        ::SendMessageW(chk_filter_kw_, BM_SETCHECK, BST_CHECKED, 0);
        chk_autoscroll_ = mk_ctrl(L"BUTTON", L"自動スクロール", BS_AUTOCHECKBOX | WS_TABSTOP, IDC_CHK_AUTOSCROLL);
        ::SendMessageW(chk_autoscroll_, BM_SETCHECK, BST_CHECKED, 0);
        lbl_kw_count_ = mk_ctrl(L"STATIC", L"除外: 0 行", SS_LEFT | SS_NOPREFIX, IDC_LBL_KW_COUNT);
        btn_save_log_ = mk_ctrl(L"BUTTON", L"ログ保存...", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_SAVE_LOG);
        btn_clear_log_ = mk_ctrl(L"BUTTON", L"クリア", BS_PUSHBUTTON | WS_TABSTOP, IDC_BTN_CLEAR_LOG);

        edt_log_ = mk_ctrl(L"EDIT", L"",
                           ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | ES_AUTOHSCROLL | WS_VSCROLL | WS_HSCROLL,
                           IDC_EDT_LOG, WS_EX_CLIENTEDGE);
        ::SendMessageW(edt_log_, WM_SETFONT, reinterpret_cast<WPARAM>(font_mono_), FALSE);
        ::SendMessageW(edt_log_, EM_SETLIMITTEXT, static_cast<WPARAM>(4 * 1024 * 1024), 0);
    }

    void layout(int W, int H) {
        if (W <= 0 || H <= 0) return;
        const int pad = dp(10);
        const int gap = dp(6);
        const int bh = dp(28);
        const int eh = dp(24);
        int y = pad;

        // Action bar
        int x = pad;
        auto place = [](HWND h, int px, int py, int pw, int ph) {
            if (h) ::MoveWindow(h, px, py, pw, ph, TRUE);
        };
        place(btn_start_,  x, y, dp(130), bh); x += dp(130) + gap;
        place(btn_stop_,   x, y, dp(84),  bh); x += dp(84) + gap;
        place(btn_build_,  x, y, dp(116), bh); x += dp(116) + gap;
        place(btn_rescan_, x, y, dp(112), bh); x += dp(112) + gap;
        place(btn_theme_,  W - pad - dp(92), y, dp(92), bh);
        place(lbl_status_, x + gap, y + dp(5), std::max(dp(120), (W - pad - dp(96)) - (x + gap)), dp(22));
        y += bh + gap;

        place(lbl_metrics_, pad, y, W - pad * 2, dp(20)); y += dp(20) + dp(2);
        place(lbl_env_,     pad, y, W - pad * 2, dp(20)); y += dp(22) + gap;

        // Group 1: Basic
        int g1h = dp(116);
        place(grp_basic_, pad, y, W - pad * 2, g1h);
        int gy = y + dp(22);
        int gx = pad + dp(10);
        int gw = W - pad * 2 - dp(20);
        place(lbl_prof_,     gx, gy + dp(4), dp(72), dp(20));
        place(cmb_profile_,  gx + dp(74), gy, std::max(dp(200), gw - dp(250)), dp(200));
        place(btn_open_cfg_, gx + gw - dp(168), gy, dp(78), eh);
        place(btn_save_cfg_, gx + gw - dp(84),  gy, dp(84), eh);
        gy += eh + gap;

        int cx = gx;
        place(lbl_host_, cx, gy + dp(4), dp(54), dp(20)); cx += dp(56);
        place(edt_host_, cx, gy, dp(120), eh); cx += dp(128);
        place(lbl_port_, cx, gy + dp(4), dp(36), dp(20)); cx += dp(38);
        place(edt_port_, cx, gy, dp(64), eh); cx += dp(74);
        place(lbl_ctx_,  cx, gy + dp(4), dp(96), dp(20)); cx += dp(98);
        place(cmb_ctx_,  cx, gy, dp(100), dp(160)); cx += dp(108);
        place(lbl_kw_s_, cx, gy + dp(4), dp(92), dp(20)); cx += dp(94);
        place(edt_kw_s_, cx, gy, dp(56), eh);
        gy += eh + gap;

        place(lbl_pack_, gx, gy + dp(4), dp(82), dp(20));
        place(edt_pack_, gx + dp(84), gy, std::max(dp(180), gw - dp(168)), eh);
        place(btn_pack_, gx + gw - dp(78), gy, dp(78), eh);
        y += g1h + gap;

        // Group 2: Runtime Control (R3 + R2)
        int g2h = dp(86);
        place(grp_rt_, pad, y, W - pad * 2, g2h);
        gy = y + dp(22);
        place(chk_lg_en_,   gx, gy + dp(2), dp(230), dp(22));
        place(lbl_lg_mode_, gx + dp(238), gy + dp(4), dp(48), dp(20));
        place(cmb_lg_mode_, gx + dp(288), gy, dp(96), dp(120));
        gy += eh + gap;

        cx = gx;
        place(chk_cv_en_,     cx, gy + dp(2), dp(148), dp(22)); cx += dp(152);
        place(lbl_cv_path_,   cx, gy + dp(4), dp(42), dp(20)); cx += dp(44);
        int cv_path_w = std::max(dp(120), gw - dp(546));
        place(edt_cv_path_,   cx, gy, cv_path_w, eh); cx += cv_path_w + gap;
        place(btn_cv_browse_, cx, gy, dp(68), eh); cx += dp(74);
        place(lbl_cv_scale_,  cx, gy + dp(4), dp(40), dp(20)); cx += dp(42);
        place(edt_cv_scale_,  cx, gy, dp(52), eh); cx += dp(58);
        place(cmb_cv_mode_,   cx, gy, dp(80), dp(100)); cx += dp(86);
        place(cmb_cv_dir_,    cx, gy, dp(88), dp(100));
        y += g2h + gap;

        // Group 3: Build
        int g3h = dp(78);
        place(grp_build_, pad, y, W - pad * 2, g3h);
        gy = y + dp(22);
        place(lbl_preset_,     gx, gy + dp(4), dp(72), dp(20));
        int preset_w = std::max(dp(220), gw - dp(430));
        place(cmb_preset_,     gx + dp(74), gy, preset_w, dp(140));
        place(chk_auto_start_, gx + dp(82) + preset_w, gy + dp(2), dp(164), dp(22));
        place(prg_build_,      gx + dp(250) + preset_w, gy + dp(2), std::max(dp(100), gw - (dp(250) + preset_w)), dp(20));
        gy += eh + dp(4);
        place(lbl_toolchain_,  gx, gy, gw, dp(20));
        y += g3h + gap;

        // Log toolbar
        place(chk_filter_kw_,  pad, y + dp(2), dp(238), dp(22));
        place(chk_autoscroll_, pad + dp(246), y + dp(2), dp(118), dp(22));
        place(lbl_kw_count_,   pad + dp(372), y + dp(4), dp(120), dp(20));
        place(btn_save_log_,   W - pad - dp(168), y, dp(90), eh);
        place(btn_clear_log_,  W - pad - dp(72),  y, dp(72), eh);
        y += eh + gap;

        // Log viewer fills remaining height
        int log_h = std::max(dp(120), H - y - pad);
        place(edt_log_, pad, y, W - pad * 2, log_h);
    }

    std::wstring get_ctrl_text(HWND h) const {
        if (!h) return {};
        int len = ::GetWindowTextLengthW(h);
        std::wstring s(static_cast<size_t>(len), L'\0');
        if (len > 0) ::GetWindowTextW(h, s.data(), len + 1);
        return s;
    }

    void set_ctrl_text(HWND h, const std::wstring& s) {
        if (h) ::SetWindowTextW(h, s.c_str());
    }

    void sync_ui_from_config() {
        set_ctrl_text(edt_host_, utf8_to_wide(cfg_.host));
        set_ctrl_text(edt_port_, std::to_wstring(cfg_.port));
        set_ctrl_text(cmb_ctx_, std::to_wstring(cfg_.max_context));
        set_ctrl_text(edt_kw_s_, utf8_to_wide(format_double_compact(cfg_.keepwarm_s)));
        set_ctrl_text(edt_pack_, utf8_to_wide(cfg_.pack_dir));

        ::SendMessageW(chk_lg_en_, BM_SETCHECK, cfg_.lang_guard_enabled ? BST_CHECKED : BST_UNCHECKED, 0);
        int lg_idx = (cfg_.lang_guard_mode == "auto") ? 1 : ((cfg_.lang_guard_mode == "ja") ? 2 : 0);
        ::SendMessageW(cmb_lg_mode_, CB_SETCURSEL, lg_idx, 0);

        ::SendMessageW(chk_cv_en_, BM_SETCHECK, cfg_.cvec_enabled ? BST_CHECKED : BST_UNCHECKED, 0);
        set_ctrl_text(edt_cv_path_, utf8_to_wide(cfg_.cvec_path));
        set_ctrl_text(edt_cv_scale_, utf8_to_wide(format_double_compact(cfg_.cvec_scale)));
        ::SendMessageW(cmb_cv_mode_, CB_SETCURSEL, cfg_.cvec_mode == "add" ? 1 : 0, 0);
        ::SendMessageW(cmb_cv_dir_, CB_SETCURSEL, cfg_.cvec_dir == "shared" ? 1 : 0, 0);
        update_option_enable_state();
    }

    void sync_config_from_ui() {
        cfg_.host = wide_to_utf8(get_ctrl_text(edt_host_));
        try { cfg_.port = std::stoi(wide_to_utf8(get_ctrl_text(edt_port_))); } catch (...) {}
        try { cfg_.max_context = std::stoi(wide_to_utf8(get_ctrl_text(cmb_ctx_))); } catch (...) {}
        try { cfg_.keepwarm_s = std::stod(wide_to_utf8(get_ctrl_text(edt_kw_s_))); } catch (...) {}
        cfg_.pack_dir = wide_to_utf8(get_ctrl_text(edt_pack_));

        cfg_.lang_guard_enabled = (::SendMessageW(chk_lg_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        int lg_idx = static_cast<int>(::SendMessageW(cmb_lg_mode_, CB_GETCURSEL, 0, 0));
        cfg_.lang_guard_mode = (lg_idx == 1) ? "auto" : ((lg_idx == 2) ? "ja" : "off");
        if (cfg_.lang_guard_enabled && cfg_.lang_guard_mode == "off") cfg_.lang_guard_mode = "auto";
        if (!cfg_.lang_guard_enabled) cfg_.lang_guard_mode = "off";

        cfg_.cvec_enabled = (::SendMessageW(chk_cv_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        cfg_.cvec_path = wide_to_utf8(get_ctrl_text(edt_cv_path_));
        try { cfg_.cvec_scale = std::stod(wide_to_utf8(get_ctrl_text(edt_cv_scale_))); } catch (...) {}
        int cm = static_cast<int>(::SendMessageW(cmb_cv_mode_, CB_GETCURSEL, 0, 0));
        cfg_.cvec_mode = (cm == 1) ? "add" : "project";
        int cd = static_cast<int>(::SendMessageW(cmb_cv_dir_, CB_GETCURSEL, 0, 0));
        cfg_.cvec_dir = (cd == 1) ? "shared" : "per-layer";
    }

    void update_option_enable_state() {
        const bool idle = (mode_ == RunMode::Idle);
        ::EnableWindow(btn_start_, idle && env_.ready_to_launch());
        ::EnableWindow(btn_stop_, !idle);
        ::EnableWindow(btn_build_, idle && (env_.ready_to_build() || env_.ready_to_build_cpu_only()));
        ::EnableWindow(btn_rescan_, idle);

        const bool lg_on = (::SendMessageW(chk_lg_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        ::EnableWindow(cmb_lg_mode_, idle && lg_on);
        const bool cv_on = (::SendMessageW(chk_cv_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        ::EnableWindow(edt_cv_path_, idle && cv_on);
        ::EnableWindow(btn_cv_browse_, idle && cv_on);
        ::EnableWindow(edt_cv_scale_, idle && cv_on);
        ::EnableWindow(cmb_cv_mode_, idle && cv_on);
        ::EnableWindow(cmb_cv_dir_, idle && cv_on);
    }

    void refresh_environment(bool load_default_cfg) {
        profiles_ = discover_config_profiles(root_dir_);
        ::SendMessageW(cmb_profile_, CB_RESETCONTENT, 0, 0);
        for (const auto& p : profiles_) {
            ::SendMessageW(cmb_profile_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(p.filename().wstring().c_str()));
        }

        if (load_default_cfg) {
            fs::path target = initial_config_;
            if (target.empty() && !profiles_.empty()) target = profiles_.front();
            if (!target.empty()) {
                std::string err;
                if (load_config_file(target, cfg_, &err)) {
                    for (size_t i = 0; i < profiles_.size(); ++i) {
                        if (profiles_[i] == target) {
                            ::SendMessageW(cmb_profile_, CB_SETCURSEL, static_cast<WPARAM>(i), 0);
                            break;
                        }
                    }
                    sync_ui_from_config();
                    append_log_ui(L"[launcher] 設定読込: " + target.wstring());
                } else {
                    append_log_ui(L"[launcher] ERROR: " + utf8_to_wide(err));
                }
            }
        }

        env_ = detect_environment(root_dir_, &cfg_, true);

        auto mark = [](bool ok) -> const wchar_t* { return ok ? L"OK" : L"未検出"; };
        std::wstring env_line = L"環境診断: Engine=" + std::wstring(mark(env_.has_engine_exe)) +
                                L" | Vision=" + mark(env_.has_vision_exe) +
                                L" | Python(.venv)=" + mark(env_.has_venv_python) +
                                L" | Server=" + mark(env_.has_server_py) +
                                L" | Model/Pack=" + mark(env_.has_model_pack);
        set_ctrl_text(lbl_env_, env_line);

        std::wstring tc = L"ツールチェーン: oneAPI=" + std::wstring(mark(env_.has_oneapi_setvars)) +
                          L" | CMake=" + mark(env_.has_cmake) +
                          L" | Ninja=" + mark(env_.has_ninja) +
                          L" | VS BuildTools=" + mark(env_.has_vs_build_tools);
        if (!env_.has_engine_exe) {
            tc += env_.ready_to_build()
                      ? L"  -> 未ビルド検出: [⚙ ビルド実行] でビルド〜起動まで完結できます"
                      : L"  -> 未ビルド検出 (oneAPI / CMake / Ninja を確認してください)";
        }
        set_ctrl_text(lbl_toolchain_, tc);
        update_option_enable_state();
    }

    void enqueue_log_from_worker(const std::wstring& line) {
        {
            std::lock_guard<std::mutex> lk(log_q_mu_);
            log_q_.push_back(line);
        }
        if (hwnd_) ::PostMessageW(hwnd_, WM_APP_LOG_READY, 0, 0);
    }

    void append_log_ui(const std::wstring& line) {
        const bool filter_kw = (::SendMessageW(chk_filter_kw_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        const bool visible = log_buf_.append(line, filter_kw);
        set_ctrl_text(lbl_kw_count_, L"除外: " + std::to_wstring(log_buf_.keepwarm_hidden_count()) + L" 行");

        // Update build progress bar if line matches Ninja [cur/total]
        if (mode_ == RunMode::Building) {
            int cur = 0, tot = 0;
            if (parse_build_progress(wide_to_utf8(line), cur, tot) && tot > 0) {
                int pct = std::clamp(static_cast<int>((cur * 100LL) / tot), 0, 100);
                ::SendMessageW(prg_build_, PBM_SETPOS, static_cast<WPARAM>(pct), 0);
                set_ctrl_text(lbl_status_, L"状態: ビルド中 [" + std::to_wstring(cur) + L"/" +
                                               std::to_wstring(tot) + L"] (" + std::to_wstring(pct) + L"%)");
            }
        }

        if (!visible || !edt_log_) return;
        std::wstring chunk = line + L"\r\n";
        int len = ::GetWindowTextLengthW(edt_log_);
        if (len > 3 * 1024 * 1024) {
            rerender_log_view();
            return;
        }
        ::SendMessageW(edt_log_, EM_SETSEL, static_cast<WPARAM>(len), static_cast<LPARAM>(len));
        ::SendMessageW(edt_log_, EM_REPLACESEL, FALSE, reinterpret_cast<LPARAM>(chunk.c_str()));
        if (::SendMessageW(chk_autoscroll_, BM_GETCHECK, 0, 0) == BST_CHECKED) {
            ::SendMessageW(edt_log_, WM_VSCROLL, SB_BOTTOM, 0);
        }
    }

    void rerender_log_view() {
        if (!edt_log_) return;
        const bool filter_kw = (::SendMessageW(chk_filter_kw_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        std::wstring full = log_buf_.render(filter_kw);
        ::SetWindowTextW(edt_log_, full.c_str());
        if (::SendMessageW(chk_autoscroll_, BM_GETCHECK, 0, 0) == BST_CHECKED) {
            int len = static_cast<int>(full.size());
            ::SendMessageW(edt_log_, EM_SETSEL, static_cast<WPARAM>(len), static_cast<LPARAM>(len));
            ::SendMessageW(edt_log_, WM_VSCROLL, SB_BOTTOM, 0);
        }
        set_ctrl_text(lbl_kw_count_, L"除外: " + std::to_wstring(log_buf_.keepwarm_hidden_count()) + L" 行");
    }

    void start_health_poller(std::string host, int port) {
        stop_health_poller();
        poller_stop_.store(false);
        poller_thread_ = std::thread([this, host = std::move(host), port]() {
            while (!poller_stop_.load()) {
                HealthSnapshot snap = poll_server_health(host, port, 1200);
                {
                    std::lock_guard<std::mutex> lk(health_mu_);
                    last_health_ = snap;
                }
                if (hwnd_) ::PostMessageW(hwnd_, WM_APP_HEALTH_DATA, 0, 0);
                for (int i = 0; i < 15 && !poller_stop_.load(); ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }
        });
    }

    void stop_health_poller() {
        poller_stop_.store(true);
        if (poller_thread_.joinable()) poller_thread_.join();
    }

    void start_server() {
        if (mode_ != RunMode::Idle) return;
        sync_config_from_ui();
        std::string verr = validate_launcher_config(cfg_);
        if (!verr.empty()) {
            append_log_ui(L"[launcher] 設定エラー: " + utf8_to_wide(verr));
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
            return;
        }
        refresh_environment(false);
        if (!env_.ready_to_launch()) {
            append_log_ui(L"[launcher] ERROR: 起動に必要なファイル (architec.exe / .venv / server.py / config) が不足しています");
            return;
        }

        // Write a runtime config copy or save active config if modified? Preserve user config cleanly:
        // Pass active config JSON plus explicit CLI flags (--host/--port/--lang-guard/--cvec-*) so .bat configs stay untouched unless user clicks Save.
        fs::path cfg_file = cfg_.config_path.empty() ? env_.config_file : fs::path(utf8_to_wide(cfg_.config_path));
        auto argv = build_server_argv(env_.python_exe.wstring(), env_.server_py.wstring(),
                                      cfg_file.wstring(), cfg_, L"architec");
        std::wstring cmdline = join_win_cmdline(argv);

        std::map<std::wstring, std::wstring> env_ov;
        env_ov[L"ZES_ENABLE_SYSMAN"] = L"1";
        env_ov[L"STRATA_SKIP_DEVICE_TUNE"] = L"1";
        env_ov[L"STRATA_ARENA_NO_REGISTER"] = L"1";
        if (!env_.serve_pythonpath.empty()) {
            std::wstring cur_pp = get_env_wide(L"PYTHONPATH");
            env_ov[L"PYTHONPATH"] = cur_pp.empty()
                                        ? env_.serve_pythonpath.wstring()
                                        : (env_.serve_pythonpath.wstring() + L";" + cur_pp);
        }
        std::vector<std::wstring> extra_paths;
        for (const auto& b : collect_oneapi_runtime_bins(env_.oneapi_root)) {
            extra_paths.push_back(b.wstring());
        }

        // Attach engine log tailer
        if (!cfg_.log_path.empty()) {
            fs::path base = cfg_.cwd.empty() ? root_dir_ : resolve_rel_path(root_dir_, cfg_.cwd);
            tailer_.attach(resolve_rel_path(base, cfg_.log_path), true);
        }

        append_log_ui(L"[launcher] サーバー起動: " + cmdline);
        std::string err;
        mode_ = RunMode::ServerRunning;
        set_ctrl_text(lbl_status_, L"状態: 起動中 (モデルロード待機)...");
        update_option_enable_state();

        bool ok = proc_.start(
            cmdline, root_dir_.wstring(), env_ov, extra_paths,
            [this](const std::wstring& ln) { enqueue_log_from_worker(ln); },
            [this](DWORD rc) {
                if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
            },
            &err);
        if (!ok) {
            mode_ = RunMode::Idle;
            set_ctrl_text(lbl_status_, L"状態: 起動失敗");
            append_log_ui(L"[launcher] ERROR: " + utf8_to_wide(err));
            update_option_enable_state();
            return;
        }
        start_health_poller(cfg_.host, cfg_.port);
        ::SetTimer(hwnd_, TIMER_TAIL_LOG, 400, nullptr);
    }

    void start_build() {
        if (mode_ != RunMode::Idle) return;
        refresh_environment(false);
        int idx = static_cast<int>(::SendMessageW(cmb_preset_, CB_GETCURSEL, 0, 0));
        BuildPreset preset = (idx == 1) ? BuildPreset::Zen5B70WithTests
                                        : ((idx == 2) ? BuildPreset::CpuOnlyTools : BuildPreset::Zen5B70Release);
        if (preset != BuildPreset::CpuOnlyTools && !env_.ready_to_build()) {
            ::MessageBoxW(hwnd_, L"ビルドにはソースツリー・Intel oneAPI setvars.bat・CMake・Ninja が必要です。",
                          L"ビルド環境不足", MB_OK | MB_ICONWARNING);
            return;
        }
        std::wstring cmdline = build_offline_compile_cmdline(env_, preset);
        append_log_ui(L"[build] 開始 (" + build_preset_id(preset) + L"): " + cmdline);

        mode_ = RunMode::Building;
        ::SendMessageW(prg_build_, PBM_SETPOS, 0, 0);
        set_ctrl_text(lbl_status_, L"状態: ビルド実行中...");
        update_option_enable_state();

        std::string err;
        bool ok = proc_.start(
            cmdline, (env_.source_dir.empty() ? root_dir_ : env_.source_dir).wstring(),
            {}, {},
            [this](const std::wstring& ln) { enqueue_log_from_worker(ln); },
            [this](DWORD rc) {
                if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
            },
            &err);
        if (!ok) {
            mode_ = RunMode::Idle;
            set_ctrl_text(lbl_status_, L"状態: ビルド起動失敗");
            append_log_ui(L"[build] ERROR: " + utf8_to_wide(err));
            update_option_enable_state();
        }
    }

    void stop_current() {
        if (mode_ == RunMode::Idle) return;
        set_ctrl_text(lbl_status_, L"状態: グレースフル停止中...");
        append_log_ui(L"[launcher] 停止要求を送信しました...");
        ::KillTimer(hwnd_, TIMER_TAIL_LOG);
        stop_health_poller();
        proc_.stop(8000);
        tailer_.detach();
        mode_ = RunMode::Idle;
        set_ctrl_text(lbl_status_, L"状態: 停止中");
        set_ctrl_text(lbl_metrics_, L"API: 停止中 | slots: - | VRAM: - | R3: OFF | R2: OFF");
        update_option_enable_state();
        append_log_ui(L"[launcher] クリーン終了完了 (子プロセス残存 0)");
    }

    void on_browse_file(HWND target_edit, const wchar_t* filter, bool save_mode = false) {
        wchar_t buf[MAX_PATH * 2]{};
        std::wstring cur = get_ctrl_text(target_edit);
        if (!cur.empty() && cur.size() < MAX_PATH * 2) {
            wcsncpy_s(buf, cur.c_str(), _TRUNCATE);
        }
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = hwnd_;
        ofn.lpstrFilter = filter;
        ofn.lpstrFile = buf;
        ofn.nMaxFile = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
        ofn.Flags = save_mode ? (OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST)
                              : (OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST);
        BOOL ok = save_mode ? ::GetSaveFileNameW(&ofn) : ::GetOpenFileNameW(&ofn);
        if (ok && target_edit) {
            set_ctrl_text(target_edit, buf);
        }
    }

    void on_browse_folder(HWND target_edit) {
        BROWSEINFOW bi{};
        bi.hwndOwner = hwnd_;
        bi.lpszTitle = L"モデルパックディレクトリを選択";
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        PIDLIST_ABSOLUTE pidl = ::SHBrowseForFolderW(&bi);
        if (pidl) {
            wchar_t path[MAX_PATH * 2]{};
            if (::SHGetPathFromIDListW(pidl, path)) {
                set_ctrl_text(target_edit, path);
            }
            ::CoTaskMemFree(pidl);
        }
    }

    void on_save_log() {
        wchar_t buf[MAX_PATH * 2] = L"architec-launcher.log";
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = hwnd_;
        ofn.lpstrFilter = L"Log Files (*.log;*.txt)\0*.log;*.txt\0All Files (*.*)\0*.*\0";
        ofn.lpstrFile = buf;
        ofn.nMaxFile = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
        ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
        if (::GetSaveFileNameW(&ofn)) {
            const bool filter_kw = (::SendMessageW(chk_filter_kw_, BM_GETCHECK, 0, 0) == BST_CHECKED);
            std::string data = log_buf_.render_utf8(filter_kw);
            std::ofstream ofs(fs::path(buf), std::ios::binary | std::ios::trunc);
            if (ofs) {
                ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
                append_log_ui(L"[launcher] ログ保存完了: " + std::wstring(buf));
            }
        }
    }

    LRESULT handle_message(UINT msg, WPARAM wp, LPARAM lp) {
        switch (msg) {
            case WM_CREATE: {
                build_controls();
                RECT rc{};
                ::GetClientRect(hwnd_, &rc);
                layout(rc.right - rc.left, rc.bottom - rc.top);
                refresh_environment(true);
                if (smoke_exit_ms_ > 0) {
                    ::SetTimer(hwnd_, TIMER_SMOKE_EXIT, static_cast<UINT>(smoke_exit_ms_), nullptr);
                }
                return 0;
            }
            case WM_SIZE:
                layout(LOWORD(lp), HIWORD(lp));
                return 0;
            case WM_GETMINMAXINFO: {
                auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
                mmi->ptMinTrackSize.x = dp(820);
                mmi->ptMinTrackSize.y = dp(620);
                return 0;
            }
            case WM_ERASEBKGND: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                RECT rc{};
                ::GetClientRect(hwnd_, &rc);
                ::FillRect(hdc, &rc, theme_.br_bg);
                return 1;
            }
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLORBTN: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                HWND ctrl = reinterpret_cast<HWND>(lp);
                if (ctrl == edt_log_) {
                    ::SetTextColor(hdc, theme_.text);
                    ::SetBkColor(hdc, theme_.log_bg);
                    return reinterpret_cast<LRESULT>(theme_.br_log);
                }
                ::SetTextColor(hdc, (ctrl == lbl_metrics_ || ctrl == lbl_env_ || ctrl == lbl_toolchain_) ? theme_.muted : theme_.text);
                ::SetBkColor(hdc, theme_.bg);
                return reinterpret_cast<LRESULT>(theme_.br_bg);
            }
            case WM_CTLCOLOREDIT:
            case WM_CTLCOLORLISTBOX: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                HWND ctrl = reinterpret_cast<HWND>(lp);
                ::SetTextColor(hdc, theme_.text);
                if (ctrl == edt_log_) {
                    ::SetBkColor(hdc, theme_.log_bg);
                    return reinterpret_cast<LRESULT>(theme_.br_log);
                }
                ::SetBkColor(hdc, theme_.surface);
                return reinterpret_cast<LRESULT>(theme_.br_surface);
            }
            case WM_TIMER: {
                if (wp == TIMER_TAIL_LOG) {
                    auto lines = tailer_.poll();
                    for (const auto& ln : lines) {
                        append_log_ui(L"[engine] " + ln);
                    }
                } else if (wp == TIMER_SMOKE_EXIT) {
                    ::KillTimer(hwnd_, TIMER_SMOKE_EXIT);
                    ::DestroyWindow(hwnd_);
                }
                return 0;
            }
            case WM_APP_LOG_READY: {
                std::deque<std::wstring> batch;
                {
                    std::lock_guard<std::mutex> lk(log_q_mu_);
                    batch.swap(log_q_);
                }
                for (const auto& ln : batch) append_log_ui(ln);
                return 0;
            }
            case WM_APP_HEALTH_DATA: {
                HealthSnapshot s;
                {
                    std::lock_guard<std::mutex> lk(health_mu_);
                    s = last_health_;
                }
                if (mode_ == RunMode::ServerRunning) {
                    if (s.reachable && s.loaded) {
                        set_ctrl_text(lbl_status_, L"状態: 稼働中 (READY)");
                    } else if (s.reachable) {
                        set_ctrl_text(lbl_status_, L"状態: 起動中 (loading...)");
                    }
                    std::wstring host_disp = utf8_to_wide(cfg_.host == "0.0.0.0" ? "127.0.0.1" : cfg_.host);
                    wchar_t mbuf[512];
                    std::swprintf(mbuf, 512,
                                  L"API: http://%ls:%d/v1 | %ls | slots=%lld | VRAM=%lld MiB | tok/s=%.1f | R3=%ls | R2=%ls(%.2g) | keepwarm=%lld",
                                  host_disp.c_str(), cfg_.port,
                                  utf8_to_wide(s.version.empty() ? "-" : s.version).c_str(),
                                  static_cast<long long>(s.expert_slots),
                                  static_cast<long long>(s.vram_free_mib),
                                  s.tok_s,
                                  utf8_to_wide(s.lang_guard_enabled ? s.lang_guard_mode : "OFF").c_str(),
                                  s.cvec_loaded ? (s.cvec_enabled ? L"ON" : L"LOADED-OFF") : L"OFF",
                                  s.cvec_scale,
                                  static_cast<long long>(s.keepwarm_count));
                    set_ctrl_text(lbl_metrics_, mbuf);
                }
                return 0;
            }
            case WM_APP_PROC_EXITED: {
                DWORD rc = static_cast<DWORD>(wp);
                RunMode prev = mode_;
                ::KillTimer(hwnd_, TIMER_TAIL_LOG);
                stop_health_poller();
                tailer_.detach();
                mode_ = RunMode::Idle;
                if (prev == RunMode::Building) {
                    if (rc == 0) {
                        ::SendMessageW(prg_build_, PBM_SETPOS, 100, 0);
                        set_ctrl_text(lbl_status_, L"状態: ビルド完了 (OK)");
                        append_log_ui(L"[build] ビルド成功 (exit=0)。環境を再検出します...");
                        refresh_environment(false);
                        if (::SendMessageW(chk_auto_start_, BM_GETCHECK, 0, 0) == BST_CHECKED && env_.ready_to_launch()) {
                            start_server();
                        }
                    } else {
                        set_ctrl_text(lbl_status_, L"状態: ビルド失敗 (rc=" + std::to_wstring(rc) + L")");
                        append_log_ui(L"[build] ERROR: ビルド失敗 (exit=" + std::to_wstring(rc) + L")");
                    }
                } else if (prev == RunMode::ServerRunning) {
                    set_ctrl_text(lbl_status_, L"状態: 終了 (rc=" + std::to_wstring(rc) + L")");
                    append_log_ui(L"[launcher] サーバープロセス終了 (rc=" + std::to_wstring(rc) + L")");
                }
                update_option_enable_state();
                return 0;
            }
            case WM_COMMAND: {
                int id = LOWORD(wp);
                int code = HIWORD(wp);
                switch (id) {
                    case IDC_BTN_START: start_server(); break;
                    case IDC_BTN_STOP: stop_current(); break;
                    case IDC_BTN_BUILD: start_build(); break;
                    case IDC_BTN_RESCAN: refresh_environment(false); break;
                    case IDC_BTN_THEME:
                        theme_.init(!theme_.dark);
                        apply_titlebar_dark(hwnd_, theme_.dark);
                        set_ctrl_text(btn_theme_, theme_.dark ? L"☀ ライト" : L"🌙 ダーク");
                        ::InvalidateRect(hwnd_, nullptr, TRUE);
                        break;
                    case IDC_CMB_PROFILE:
                        if (code == CBN_SELCHANGE) {
                            int idx = static_cast<int>(::SendMessageW(cmb_profile_, CB_GETCURSEL, 0, 0));
                            if (idx >= 0 && static_cast<size_t>(idx) < profiles_.size()) {
                                std::string err;
                                if (load_config_file(profiles_[idx], cfg_, &err)) {
                                    sync_ui_from_config();
                                    refresh_environment(false);
                                    append_log_ui(L"[launcher] プロファイル切替: " + profiles_[idx].filename().wstring());
                                }
                            }
                        }
                        break;
                    case IDC_BTN_OPEN_CFG: {
                        wchar_t buf[MAX_PATH * 2]{};
                        OPENFILENAMEW ofn{};
                        ofn.lStructSize = sizeof(ofn);
                        ofn.hwndOwner = hwnd_;
                        ofn.lpstrFilter = L"JSON Config (*.json)\0*.json\0All Files (*.*)\0*.*\0";
                        ofn.lpstrFile = buf;
                        ofn.nMaxFile = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
                        ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
                        if (::GetOpenFileNameW(&ofn)) {
                            std::string err;
                            if (load_config_file(fs::path(buf), cfg_, &err)) {
                                sync_ui_from_config();
                                refresh_environment(false);
                                append_log_ui(L"[launcher] 設定読込: " + std::wstring(buf));
                            } else {
                                ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"読込失敗", MB_OK | MB_ICONERROR);
                            }
                        }
                        break;
                    }
                    case IDC_BTN_SAVE_CFG: {
                        sync_config_from_ui();
                        std::string verr = validate_launcher_config(cfg_);
                        if (!verr.empty()) {
                            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
                            break;
                        }
                        fs::path dst = cfg_.config_path.empty() ? (root_dir_ / L"config" / L"architec.json")
                                                                : fs::path(utf8_to_wide(cfg_.config_path));
                        std::string err;
                        if (save_config_file(dst, cfg_, &err)) {
                            cfg_.config_path = wide_to_utf8(dst.wstring());
                            append_log_ui(L"[launcher] 設定保存完了: " + dst.wstring());
                        } else {
                            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"保存失敗", MB_OK | MB_ICONERROR);
                        }
                        break;
                    }
                    case IDC_BTN_BROWSE_PACK: on_browse_folder(edt_pack_); break;
                    case IDC_BTN_BROWSE_CV:
                        on_browse_file(edt_cv_path_, L"GGUF Control Vector (*.gguf)\0*.gguf\0All Files (*.*)\0*.*\0");
                        break;
                    case IDC_CHK_LG_EN:
                        if (::SendMessageW(chk_lg_en_, BM_GETCHECK, 0, 0) == BST_CHECKED &&
                            ::SendMessageW(cmb_lg_mode_, CB_GETCURSEL, 0, 0) == 0) {
                            ::SendMessageW(cmb_lg_mode_, CB_SETCURSEL, 1, 0);
                        } else if (::SendMessageW(chk_lg_en_, BM_GETCHECK, 0, 0) == BST_UNCHECKED) {
                            ::SendMessageW(cmb_lg_mode_, CB_SETCURSEL, 0, 0);
                        }
                        update_option_enable_state();
                        break;
                    case IDC_CHK_CV_EN:
                        update_option_enable_state();
                        break;
                    case IDC_CHK_FILTER_KW:
                        rerender_log_view();
                        break;
                    case IDC_BTN_SAVE_LOG:
                        on_save_log();
                        break;
                    case IDC_BTN_CLEAR_LOG:
                        log_buf_.clear();
                        set_ctrl_text(edt_log_, L"");
                        set_ctrl_text(lbl_kw_count_, L"除外: 0 行");
                        break;
                }
                return 0;
            }
            case WM_CLOSE:
                stop_current();
                ::DestroyWindow(hwnd_);
                return 0;
            case WM_DESTROY:
                ::PostQuitMessage(0);
                return 0;
            default:
                return ::DefWindowProcW(hwnd_, msg, wp, lp);
        }
    }

    fs::path root_dir_;
    fs::path initial_config_;
    int smoke_exit_ms_ = 0;
    int dpi_ = 96;

    HWND hwnd_ = nullptr;
    HFONT font_ui_ = nullptr;
    HFONT font_bold_ = nullptr;
    HFONT font_mono_ = nullptr;
    ThemePalette theme_;

    // Controls
    HWND btn_start_ = nullptr, btn_stop_ = nullptr, btn_build_ = nullptr, btn_rescan_ = nullptr, btn_theme_ = nullptr;
    HWND lbl_status_ = nullptr, lbl_metrics_ = nullptr, lbl_env_ = nullptr;
    HWND grp_basic_ = nullptr, lbl_prof_ = nullptr, cmb_profile_ = nullptr, btn_open_cfg_ = nullptr, btn_save_cfg_ = nullptr;
    HWND lbl_host_ = nullptr, edt_host_ = nullptr, lbl_port_ = nullptr, edt_port_ = nullptr;
    HWND lbl_ctx_ = nullptr, cmb_ctx_ = nullptr, lbl_kw_s_ = nullptr, edt_kw_s_ = nullptr;
    HWND lbl_pack_ = nullptr, edt_pack_ = nullptr, btn_pack_ = nullptr;
    HWND grp_rt_ = nullptr, chk_lg_en_ = nullptr, lbl_lg_mode_ = nullptr, cmb_lg_mode_ = nullptr;
    HWND chk_cv_en_ = nullptr, lbl_cv_path_ = nullptr, edt_cv_path_ = nullptr, btn_cv_browse_ = nullptr;
    HWND lbl_cv_scale_ = nullptr, edt_cv_scale_ = nullptr, cmb_cv_mode_ = nullptr, cmb_cv_dir_ = nullptr;
    HWND grp_build_ = nullptr, lbl_preset_ = nullptr, cmb_preset_ = nullptr, chk_auto_start_ = nullptr;
    HWND prg_build_ = nullptr, lbl_toolchain_ = nullptr;
    HWND chk_filter_kw_ = nullptr, chk_autoscroll_ = nullptr, lbl_kw_count_ = nullptr;
    HWND btn_save_log_ = nullptr, btn_clear_log_ = nullptr, edt_log_ = nullptr;

    // State
    LauncherConfig cfg_;
    EnvironmentStatus env_;
    std::vector<fs::path> profiles_;
    RunMode mode_ = RunMode::Idle;
    ManagedProcess proc_;
    LogRingBuffer log_buf_;
    LogFileTailer tailer_;

    std::mutex log_q_mu_;
    std::deque<std::wstring> log_q_;

    std::atomic<bool> poller_stop_{true};
    std::thread poller_thread_;
    std::mutex health_mu_;
    HealthSnapshot last_health_;
};

}  // namespace ui
}  // namespace archi::launcher

#endif  // _WIN32
