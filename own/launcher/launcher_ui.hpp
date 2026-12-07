// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Pure Win32 GUI Launcher v1.1 (C++20, Common Controls v6, full Dark/Light owner-draw theme,
// Per-Monitor DPI, setvars.bat full env capture, pack companion auto-sync, zero external DLLs).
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
#include <shellapi.h>
#include <shlobj.h>
#include <uxtheme.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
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

constexpr UINT_PTR TIMER_TAIL_LOG   = 1;
constexpr UINT_PTR TIMER_SMOKE_EXIT = 2;

enum ControlId : int {
    IDC_BTN_START = 1001,
    IDC_BTN_STOP,
    IDC_BTN_BUILD,
    IDC_BTN_RESCAN,
    IDC_BTN_ADMIN,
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
    IDC_CMB_PACK,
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
    COLORREF bg = RGB(24, 26, 32);
    COLORREF card = RGB(31, 34, 42);
    COLORREF border = RGB(62, 68, 82);
    COLORREF input_bg = RGB(39, 43, 53);
    COLORREF log_bg = RGB(16, 18, 22);
    COLORREF text = RGB(238, 241, 246);
    COLORREF muted = RGB(162, 172, 188);
    COLORREF btn_bg = RGB(48, 53, 66);
    COLORREF btn_hot = RGB(62, 68, 84);
    COLORREF btn_press = RGB(38, 42, 52);
    COLORREF btn_dis = RGB(34, 37, 45);
    COLORREF btn_dis_text = RGB(102, 110, 124);
    COLORREF accent = RGB(46, 128, 224);
    COLORREF accent_hot = RGB(66, 146, 238);
    COLORREF danger = RGB(196, 62, 62);
    COLORREF danger_hot = RGB(218, 80, 80);

    HBRUSH br_bg = nullptr;
    HBRUSH br_card = nullptr;
    HBRUSH br_input = nullptr;
    HBRUSH br_log = nullptr;

    void init(bool is_dark) {
        cleanup();
        dark = is_dark;
        if (dark) {
            bg = RGB(24, 26, 32);
            card = RGB(31, 34, 42);
            border = RGB(62, 68, 82);
            input_bg = RGB(39, 43, 53);
            log_bg = RGB(16, 18, 22);
            text = RGB(238, 241, 246);
            muted = RGB(162, 172, 188);
            btn_bg = RGB(48, 53, 66);
            btn_hot = RGB(64, 70, 88);
            btn_press = RGB(38, 42, 52);
            btn_dis = RGB(34, 37, 45);
            btn_dis_text = RGB(102, 110, 124);
            accent = RGB(46, 128, 224);
            accent_hot = RGB(66, 146, 238);
            danger = RGB(196, 62, 62);
            danger_hot = RGB(218, 80, 80);
        } else {
            bg = RGB(242, 245, 249);
            card = RGB(255, 255, 255);
            border = RGB(204, 212, 224);
            input_bg = RGB(255, 255, 255);
            log_bg = RGB(250, 251, 253);
            text = RGB(24, 28, 36);
            muted = RGB(92, 102, 118);
            btn_bg = RGB(230, 235, 242);
            btn_hot = RGB(214, 222, 234);
            btn_press = RGB(198, 208, 222);
            btn_dis = RGB(238, 240, 244);
            btn_dis_text = RGB(154, 162, 176);
            accent = RGB(28, 108, 206);
            accent_hot = RGB(46, 126, 224);
            danger = RGB(194, 48, 48);
            danger_hot = RGB(216, 66, 66);
        }
        br_bg = ::CreateSolidBrush(bg);
        br_card = ::CreateSolidBrush(card);
        br_input = ::CreateSolidBrush(input_bg);
        br_log = ::CreateSolidBrush(log_bg);
    }

    void cleanup() {
        if (br_bg) { ::DeleteObject(br_bg); br_bg = nullptr; }
        if (br_card) { ::DeleteObject(br_card); br_card = nullptr; }
        if (br_input) { ::DeleteObject(br_input); br_input = nullptr; }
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
    if (FAILED(::DwmSetWindowAttribute(hwnd, 20, &d, sizeof(d)))) {
        ::DwmSetWindowAttribute(hwnd, 19, &d, sizeof(d));
    }
}

struct SectionBox {
    RECT rc{};
    std::wstring title;
};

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

        int w = 1020, h = 790;
        std::wstring title = L"ArcHitecture Launcher v1.1 (C++20 / Win32 / Zero DLLs)";
        if (is_process_elevated()) title += L" [管理者]";
        hwnd_ = ::CreateWindowExW(
            0, cls_name, title.c_str(),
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

    // Subclass procedure for owner-drawn buttons so hover state repaints cleanly without theme glitches
    static LRESULT CALLBACK btn_subclass_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp,
                                              UINT_PTR, DWORD_PTR dwRef) {
        auto* self = reinterpret_cast<LauncherWindow*>(dwRef);
        if (msg == WM_MOUSEMOVE) {
            if (self->hovered_btn_ != hwnd) {
                self->hovered_btn_ = hwnd;
                TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd, 0};
                ::TrackMouseEvent(&tme);
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
        } else if (msg == WM_MOUSELEAVE) {
            if (self->hovered_btn_ == hwnd) {
                self->hovered_btn_ = nullptr;
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
        } else if (msg == WM_NCDESTROY) {
            ::RemoveWindowSubclass(hwnd, &LauncherWindow::btn_subclass_proc, 1);
        }
        return ::DefSubclassProc(hwnd, msg, wp, lp);
    }

    int dp(int px) const { return ::MulDiv(px, dpi_, 96); }

    void create_fonts() {
        if (font_ui_) ::DeleteObject(font_ui_);
        if (font_bold_) ::DeleteObject(font_bold_);
        if (font_mono_) ::DeleteObject(font_mono_);
        font_ui_ = ::CreateFontW(-dp(13), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                 DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                 CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        font_bold_ = ::CreateFontW(-dp(13), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        font_mono_ = ::CreateFontW(-dp(12), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    }

    HWND mk_ctrl(const wchar_t* cls, const wchar_t* text, DWORD style, int id,
                 DWORD ex_style = 0, bool on_card = false) {
        HWND c = ::CreateWindowExW(ex_style, cls, text, style | WS_CHILD | WS_VISIBLE,
                                   0, 0, 10, 10, hwnd_,
                                   reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                   ::GetModuleHandleW(nullptr), nullptr);
        if (c && font_ui_) ::SendMessageW(c, WM_SETFONT, reinterpret_cast<WPARAM>(font_ui_), FALSE);
        if (c && on_card) card_ctrls_.push_back(c);
        return c;
    }

    HWND mk_btn(const wchar_t* text, int id, bool on_card = false) {
        HWND b = mk_ctrl(L"BUTTON", text, BS_OWNERDRAW | WS_TABSTOP, id, 0, on_card);
        if (b) {
            owner_btns_.push_back(b);
            ::SetWindowSubclass(b, &LauncherWindow::btn_subclass_proc, 1, reinterpret_cast<DWORD_PTR>(this));
        }
        return b;
    }

    HWND mk_chk(const wchar_t* text, int id, bool on_card = false) {
        HWND c = mk_ctrl(L"BUTTON", text, BS_AUTOCHECKBOX | WS_TABSTOP, id, 0, on_card);
        if (c) {
            // Classic style lets WM_CTLCOLORSTATIC control dark/light text & background 100% deterministically
            ::SetWindowTheme(c, L"", L"");
            checkboxes_.push_back(c);
        }
        return c;
    }

    bool is_on_card(HWND h) const {
        return std::find(card_ctrls_.begin(), card_ctrls_.end(), h) != card_ctrls_.end();
    }

    void apply_theme(bool dark) {
        theme_.init(dark);
        apply_titlebar_dark(hwnd_, dark);
        set_ctrl_text(btn_theme_, dark ? L"ライト切替" : L"ダーク切替");

        const wchar_t* edit_theme = dark ? L"DarkMode_Explorer" : L"Explorer";
        const wchar_t* cmb_theme  = dark ? L"DarkMode_CFD" : L"CFD";

        for (HWND e : edits_) ::SetWindowTheme(e, edit_theme, nullptr);
        for (HWND c : combos_) ::SetWindowTheme(c, cmb_theme, nullptr);
        if (edt_log_) ::SetWindowTheme(edt_log_, edit_theme, nullptr);
        for (HWND chk : checkboxes_) ::SetWindowTheme(chk, L"", L"");
        if (prg_build_) {
            ::SetWindowTheme(prg_build_, L"", L"");
            ::SendMessageW(prg_build_, PBM_SETBKCOLOR, 0, static_cast<LPARAM>(theme_.input_bg));
            ::SendMessageW(prg_build_, PBM_SETBARCOLOR, 0, static_cast<LPARAM>(theme_.accent));
        }

        // Force non-client titlebar & every child control to repaint immediately (zero stale artifacts)
        ::SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
                       SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED);
        ::RedrawWindow(hwnd_, nullptr, nullptr,
                       RDW_ERASE | RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_UPDATENOW | RDW_FRAME);
    }

    void build_controls() {
        dpi_ = static_cast<int>(::GetDpiForWindow(hwnd_));
        if (dpi_ <= 0) dpi_ = 96;
        create_fonts();

        // Top action bar
        btn_start_  = mk_btn(L"▶ サーバー起動", IDC_BTN_START);
        btn_stop_   = mk_btn(L"■ 停止", IDC_BTN_STOP);
        btn_build_  = mk_btn(L"⚙ ビルド実行", IDC_BTN_BUILD);
        btn_rescan_ = mk_btn(L"↻ 環境再検出", IDC_BTN_RESCAN);
        btn_admin_  = mk_btn(is_process_elevated() ? L"管理者: 有効" : L"管理者で再起動", IDC_BTN_ADMIN);
        if (is_process_elevated()) ::EnableWindow(btn_admin_, FALSE);
        btn_theme_  = mk_btn(L"ライト切替", IDC_BTN_THEME);

        lbl_status_  = mk_ctrl(L"STATIC", L"状態: 停止中", SS_LEFT | SS_NOPREFIX, IDC_LBL_STATUS);
        ::SendMessageW(lbl_status_, WM_SETFONT, reinterpret_cast<WPARAM>(font_bold_), FALSE);
        lbl_metrics_ = mk_ctrl(L"STATIC", L"API: 停止中 | pack: - | slots: - | VRAM: - | R3: OFF | R2: OFF", SS_LEFT | SS_NOPREFIX, IDC_LBL_METRICS);
        lbl_env_     = mk_ctrl(L"STATIC", L"環境診断中...", SS_LEFT | SS_NOPREFIX, IDC_LBL_ENV);

        // Card 1: Basic settings
        lbl_prof_     = mk_ctrl(L"STATIC", L"設定 JSON:", SS_LEFT, 0, 0, true);
        cmb_profile_  = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, IDC_CMB_PROFILE, 0, true);
        combos_.push_back(cmb_profile_);
        btn_open_cfg_ = mk_btn(L"開く...", IDC_BTN_OPEN_CFG, true);
        btn_save_cfg_ = mk_btn(L"設定保存", IDC_BTN_SAVE_CFG, true);

        lbl_host_ = mk_ctrl(L"STATIC", L"Bind IP:", SS_LEFT, 0, 0, true);
        edt_host_ = mk_ctrl(L"EDIT", L"127.0.0.1", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_HOST, WS_EX_CLIENTEDGE, true);
        edits_.push_back(edt_host_);
        lbl_port_ = mk_ctrl(L"STATIC", L"Port:", SS_LEFT, 0, 0, true);
        edt_port_ = mk_ctrl(L"EDIT", L"8080", ES_AUTOHSCROLL | ES_NUMBER | WS_TABSTOP, IDC_EDT_PORT, WS_EX_CLIENTEDGE, true);
        edits_.push_back(edt_port_);
        lbl_ctx_  = mk_ctrl(L"STATIC", L"コンテキスト長:", SS_LEFT, 0, 0, true);
        cmb_ctx_  = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWN | WS_VSCROLL | WS_TABSTOP, IDC_CMB_CTX, 0, true);
        combos_.push_back(cmb_ctx_);
        for (const wchar_t* c : {L"32768", L"65536", L"131072", L"196608", L"262144"}) {
            ::SendMessageW(cmb_ctx_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
        }
        lbl_kw_s_ = mk_ctrl(L"STATIC", L"keepwarm(秒):", SS_LEFT, 0, 0, true);
        edt_kw_s_ = mk_ctrl(L"EDIT", L"25", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_KEEPWARM, WS_EX_CLIENTEDGE, true);
        edits_.push_back(edt_kw_s_);

        lbl_pack_ = mk_ctrl(L"STATIC", L"モデルパック:", SS_LEFT, 0, 0, true);
        cmb_pack_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWN | CBS_AUTOHSCROLL | WS_VSCROLL | WS_TABSTOP, IDC_CMB_PACK, 0, true);
        combos_.push_back(cmb_pack_);
        btn_pack_ = mk_btn(L"参照...", IDC_BTN_BROWSE_PACK, true);

        // Card 2: Runtime controls (R3 + R2, default OFF)
        chk_lg_en_   = mk_chk(L"R3 日本語補正 (Language Guard)", IDC_CHK_LG_EN, true);
        lbl_lg_mode_ = mk_ctrl(L"STATIC", L"モード:", SS_LEFT, 0, 0, true);
        cmb_lg_mode_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_LG_MODE, 0, true);
        combos_.push_back(cmb_lg_mode_);
        for (const wchar_t* m : {L"off", L"auto", L"ja"}) {
            ::SendMessageW(cmb_lg_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(m));
        }

        chk_cv_en_     = mk_chk(L"R2 Control Vector", IDC_CHK_CV_EN, true);
        lbl_cv_path_   = mk_ctrl(L"STATIC", L"GGUF:", SS_LEFT, 0, 0, true);
        edt_cv_path_   = mk_ctrl(L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_CV_PATH, WS_EX_CLIENTEDGE, true);
        edits_.push_back(edt_cv_path_);
        btn_cv_browse_ = mk_btn(L"参照...", IDC_BTN_BROWSE_CV, true);
        lbl_cv_scale_  = mk_ctrl(L"STATIC", L"scale:", SS_LEFT, 0, 0, true);
        edt_cv_scale_  = mk_ctrl(L"EDIT", L"1.0", ES_AUTOHSCROLL | WS_TABSTOP, IDC_EDT_CV_SCALE, WS_EX_CLIENTEDGE, true);
        edits_.push_back(edt_cv_scale_);
        cmb_cv_mode_   = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_CV_MODE, 0, true);
        combos_.push_back(cmb_cv_mode_);
        ::SendMessageW(cmb_cv_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"project"));
        ::SendMessageW(cmb_cv_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"add"));
        cmb_cv_dir_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_CV_DIR, 0, true);
        combos_.push_back(cmb_cv_dir_);
        ::SendMessageW(cmb_cv_dir_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"per-layer"));
        ::SendMessageW(cmb_cv_dir_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"shared"));

        // Card 3: Build & Toolchain
        lbl_preset_ = mk_ctrl(L"STATIC", L"プリセット:", SS_LEFT, 0, 0, true);
        cmb_preset_ = mk_ctrl(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, IDC_CMB_PRESET, 0, true);
        combos_.push_back(cmb_preset_);
        ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(build_preset_label(BuildPreset::Zen5B70Release).c_str()));
        ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(build_preset_label(BuildPreset::Zen5B70WithTests).c_str()));
        ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(build_preset_label(BuildPreset::CpuOnlyTools).c_str()));
        ::SendMessageW(cmb_preset_, CB_SETCURSEL, 0, 0);
        chk_auto_start_ = mk_chk(L"ビルド完了後に自動起動", IDC_CHK_AUTO_START, true);
        prg_build_      = mk_ctrl(PROGRESS_CLASSW, L"", PBS_SMOOTH, IDC_PRG_BUILD, 0, true);
        ::SendMessageW(prg_build_, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
        lbl_toolchain_  = mk_ctrl(L"STATIC", L"ツールチェーン確認中...", SS_LEFT | SS_NOPREFIX, IDC_LBL_TOOLCHAIN, 0, true);

        // Log viewer toolbar & box
        chk_filter_kw_  = mk_chk(L"keepwarm 定期ログを除外 (既定 ON)", IDC_CHK_FILTER_KW);
        ::SendMessageW(chk_filter_kw_, BM_SETCHECK, BST_CHECKED, 0);
        chk_autoscroll_ = mk_chk(L"自動スクロール", IDC_CHK_AUTOSCROLL);
        ::SendMessageW(chk_autoscroll_, BM_SETCHECK, BST_CHECKED, 0);
        lbl_kw_count_   = mk_ctrl(L"STATIC", L"除外: 0 行", SS_LEFT | SS_NOPREFIX, IDC_LBL_KW_COUNT);
        btn_save_log_   = mk_btn(L"ログ保存...", IDC_BTN_SAVE_LOG);
        btn_clear_log_  = mk_btn(L"クリア", IDC_BTN_CLEAR_LOG);

        edt_log_ = mk_ctrl(L"EDIT", L"",
                           ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | ES_AUTOHSCROLL | WS_VSCROLL | WS_HSCROLL,
                           IDC_EDT_LOG, WS_EX_CLIENTEDGE);
        ::SendMessageW(edt_log_, WM_SETFONT, reinterpret_cast<WPARAM>(font_mono_), FALSE);
        ::SendMessageW(edt_log_, EM_SETLIMITTEXT, static_cast<WPARAM>(4 * 1024 * 1024), 0);

        apply_theme(detect_system_dark_mode());
    }

    void layout(int W, int H) {
        if (W <= 0 || H <= 0) return;
        const int pad = dp(10);
        const int gap = dp(6);
        const int bh = dp(28);
        const int eh = dp(24);
        int y = pad;

        auto place = [](HWND h, int px, int py, int pw, int ph) {
            if (h) ::MoveWindow(h, px, py, pw, ph, TRUE);
        };

        // Top bar
        int x = pad;
        place(btn_start_,  x, y, dp(126), bh); x += dp(126) + gap;
        place(btn_stop_,   x, y, dp(76),  bh); x += dp(76) + gap;
        place(btn_build_,  x, y, dp(108), bh); x += dp(108) + gap;
        place(btn_rescan_, x, y, dp(104), bh); x += dp(104) + gap;
        place(btn_theme_,  W - pad - dp(86), y, dp(86), bh);
        place(btn_admin_,  W - pad - dp(86) - gap - dp(112), y, dp(112), bh);
        int status_right = W - pad - dp(86) - gap - dp(112) - gap;
        place(lbl_status_, x + gap, y + dp(5), std::max(dp(100), status_right - (x + gap)), dp(22));
        y += bh + gap;

        place(lbl_metrics_, pad, y, W - pad * 2, dp(20)); y += dp(20) + dp(2);
        place(lbl_env_,     pad, y, W - pad * 2, dp(20)); y += dp(22) + gap;

        sections_.clear();

        // Card 1: Basic settings
        int g1h = dp(116);
        sections_.push_back({{pad, y, W - pad, y + g1h}, L"基本設定・プロファイル (.bat / JSON 完全互換)"});
        int gy = y + dp(24);
        int gx = pad + dp(10);
        int gw = W - pad * 2 - dp(20);
        place(lbl_prof_,     gx, gy + dp(4), dp(72), dp(20));
        place(cmb_profile_,  gx + dp(74), gy, std::max(dp(200), gw - dp(250)), dp(240));
        place(btn_open_cfg_, gx + gw - dp(168), gy, dp(78), eh);
        place(btn_save_cfg_, gx + gw - dp(84),  gy, dp(84), eh);
        gy += eh + gap;

        int cx = gx;
        place(lbl_host_, cx, gy + dp(4), dp(54), dp(20)); cx += dp(56);
        place(edt_host_, cx, gy, dp(120), eh); cx += dp(128);
        place(lbl_port_, cx, gy + dp(4), dp(36), dp(20)); cx += dp(38);
        place(edt_port_, cx, gy, dp(64), eh); cx += dp(74);
        place(lbl_ctx_,  cx, gy + dp(4), dp(96), dp(20)); cx += dp(98);
        place(cmb_ctx_,  cx, gy, dp(104), dp(180)); cx += dp(112);
        place(lbl_kw_s_, cx, gy + dp(4), dp(92), dp(20)); cx += dp(94);
        place(edt_kw_s_, cx, gy, dp(56), eh);
        gy += eh + gap;

        place(lbl_pack_, gx, gy + dp(4), dp(82), dp(20));
        place(cmb_pack_, gx + dp(84), gy, std::max(dp(200), gw - dp(168)), dp(200));
        place(btn_pack_, gx + gw - dp(78), gy, dp(78), eh);
        y += g1h + gap;

        // Card 2: Runtime Controls (R3 + R2)
        int g2h = dp(86);
        sections_.push_back({{pad, y, W - pad, y + g2h}, L"ランタイム制御オプション (R3 日本語補正 / R2 Control Vector — いずれも既定 OFF)"});
        gy = y + dp(24);
        place(chk_lg_en_,   gx, gy + dp(2), dp(236), dp(22));
        place(lbl_lg_mode_, gx + dp(244), gy + dp(4), dp(48), dp(20));
        place(cmb_lg_mode_, gx + dp(294), gy, dp(96), dp(140));
        gy += eh + gap;

        cx = gx;
        place(chk_cv_en_,     cx, gy + dp(2), dp(150), dp(22)); cx += dp(154);
        place(lbl_cv_path_,   cx, gy + dp(4), dp(42), dp(20)); cx += dp(44);
        int cv_path_w = std::max(dp(120), gw - dp(548));
        place(edt_cv_path_,   cx, gy, cv_path_w, eh); cx += cv_path_w + gap;
        place(btn_cv_browse_, cx, gy, dp(68), eh); cx += dp(74);
        place(lbl_cv_scale_,  cx, gy + dp(4), dp(40), dp(20)); cx += dp(42);
        place(edt_cv_scale_,  cx, gy, dp(52), eh); cx += dp(58);
        place(cmb_cv_mode_,   cx, gy, dp(80), dp(120)); cx += dp(86);
        place(cmb_cv_dir_,    cx, gy, dp(88), dp(120));
        y += g2h + gap;

        // Card 3: Build & Toolchain
        int g3h = dp(80);
        sections_.push_back({{pad, y, W - pad, y + g3h}, L"未ビルド検出・オフラインビルド (oneAPI / CMake / Ninja)"});
        gy = y + dp(24);
        place(lbl_preset_,     gx, gy + dp(4), dp(72), dp(20));
        int preset_w = std::max(dp(220), gw - dp(430));
        place(cmb_preset_,     gx + dp(74), gy, preset_w, dp(160));
        place(chk_auto_start_, gx + dp(82) + preset_w, gy + dp(2), dp(164), dp(22));
        place(prg_build_,      gx + dp(250) + preset_w, gy + dp(2), std::max(dp(100), gw - (dp(250) + preset_w)), dp(20));
        gy += eh + dp(4);
        place(lbl_toolchain_,  gx, gy, gw, dp(20));
        y += g3h + gap;

        // Log toolbar
        place(chk_filter_kw_,  pad, y + dp(2), dp(244), dp(22));
        place(chk_autoscroll_, pad + dp(252), y + dp(2), dp(118), dp(22));
        place(lbl_kw_count_,   pad + dp(378), y + dp(4), dp(120), dp(20));
        place(btn_save_log_,   W - pad - dp(168), y, dp(90), eh);
        place(btn_clear_log_,  W - pad - dp(72),  y, dp(72), eh);
        y += eh + gap;

        int log_h = std::max(dp(120), H - y - pad);
        place(edt_log_, pad, y, W - pad * 2, log_h);
        ::InvalidateRect(hwnd_, nullptr, TRUE);
    }

    void draw_owner_button(const DRAWITEMSTRUCT* dis) {
        if (!dis) return;
        HDC hdc = dis->hDC;
        RECT rc = dis->rcItem;
        const bool disabled = (dis->itemState & ODS_DISABLED) != 0;
        const bool pressed  = (dis->itemState & ODS_SELECTED) != 0;
        const bool focused  = (dis->itemState & ODS_FOCUS) != 0;
        const bool hovered  = (dis->hwndItem == hovered_btn_);

        COLORREF fill = theme_.btn_bg;
        COLORREF txt  = theme_.text;
        COLORREF brd  = theme_.border;

        if (disabled) {
            fill = theme_.btn_dis;
            txt  = theme_.btn_dis_text;
        } else if (dis->CtlID == IDC_BTN_START) {
            fill = pressed ? theme_.accent : (hovered ? theme_.accent_hot : theme_.accent);
            txt  = RGB(255, 255, 255);
            brd  = fill;
        } else if (dis->CtlID == IDC_BTN_STOP) {
            fill = pressed ? theme_.danger : (hovered ? theme_.danger_hot : theme_.danger);
            txt  = RGB(255, 255, 255);
            brd  = fill;
        } else {
            fill = pressed ? theme_.btn_press : (hovered ? theme_.btn_hot : theme_.btn_bg);
        }

        HBRUSH br = ::CreateSolidBrush(fill);
        HPEN pen = ::CreatePen(PS_SOLID, 1, focused ? theme_.accent : brd);
        HGDIOBJ old_br = ::SelectObject(hdc, br);
        HGDIOBJ old_pen = ::SelectObject(hdc, pen);
        ::RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, dp(4), dp(4));
        ::SelectObject(hdc, old_br);
        ::SelectObject(hdc, old_pen);
        ::DeleteObject(br);
        ::DeleteObject(pen);

        std::wstring label = get_ctrl_text(dis->hwndItem);
        ::SetBkMode(hdc, TRANSPARENT);
        ::SetTextColor(hdc, txt);
        HGDIOBJ old_f = ::SelectObject(hdc, (dis->CtlID == IDC_BTN_START || dis->CtlID == IDC_BTN_STOP) ? font_bold_ : font_ui_);
        ::DrawTextW(hdc, label.c_str(), static_cast<int>(label.size()), &rc,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
        ::SelectObject(hdc, old_f);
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

    void repopulate_profile_combo(const fs::path& active_path) {
        profiles_ = discover_config_profiles(root_dir_);
        if (!active_path.empty()) {
            fs::path norm = active_path.lexically_normal();
            bool found = false;
            for (const auto& p : profiles_) {
                if (_wcsicmp(p.lexically_normal().wstring().c_str(), norm.wstring().c_str()) == 0) {
                    found = true;
                    break;
                }
            }
            if (!found) profiles_.insert(profiles_.begin(), norm);
        }
        ::SendMessageW(cmb_profile_, CB_RESETCONTENT, 0, 0);
        int sel_idx = -1;
        for (size_t i = 0; i < profiles_.size(); ++i) {
            ::SendMessageW(cmb_profile_, CB_ADDSTRING, 0,
                           reinterpret_cast<LPARAM>(profiles_[i].filename().wstring().c_str()));
            if (!active_path.empty() &&
                _wcsicmp(profiles_[i].lexically_normal().wstring().c_str(),
                         active_path.lexically_normal().wstring().c_str()) == 0) {
                sel_idx = static_cast<int>(i);
            }
        }
        if (sel_idx >= 0) {
            ::SendMessageW(cmb_profile_, CB_SETCURSEL, static_cast<WPARAM>(sel_idx), 0);
        } else if (!profiles_.empty()) {
            ::SendMessageW(cmb_profile_, CB_SETCURSEL, 0, 0);
        }
    }

    void repopulate_pack_combo() {
        packs_ = discover_model_packs(cfg_, root_dir_);
        ::SendMessageW(cmb_pack_, CB_RESETCONTENT, 0, 0);
        for (const auto& p : packs_) {
            ::SendMessageW(cmb_pack_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(p.wstring().c_str()));
        }
        set_ctrl_text(cmb_pack_, utf8_to_wide(cfg_.pack_dir));
    }

    void sync_ui_from_config() {
        set_ctrl_text(edt_host_, utf8_to_wide(cfg_.host));
        set_ctrl_text(edt_port_, std::to_wstring(cfg_.port));
        set_ctrl_text(cmb_ctx_, std::to_wstring(cfg_.max_context));
        set_ctrl_text(edt_kw_s_, utf8_to_wide(format_double_compact(cfg_.keepwarm_s)));
        repopulate_pack_combo();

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

    void sync_config_from_ui(bool resolve_pack = true) {
        cfg_.host = wide_to_utf8(get_ctrl_text(edt_host_));
        try { cfg_.port = std::stoi(wide_to_utf8(get_ctrl_text(edt_port_))); } catch (...) {}
        try { cfg_.max_context = std::stoi(wide_to_utf8(get_ctrl_text(cmb_ctx_))); } catch (...) {}
        try { cfg_.keepwarm_s = std::stod(wide_to_utf8(get_ctrl_text(edt_kw_s_))); } catch (...) {}

        std::string new_pack = wide_to_utf8(get_ctrl_text(cmb_pack_));
        bool pack_changed = (new_pack != cfg_.pack_dir);
        cfg_.pack_dir = new_pack;
        if (resolve_pack && !cfg_.pack_dir.empty()) {
            std::vector<std::string> notes;
            if (sync_pack_companions(cfg_, root_dir_, &notes) && pack_changed) {
                for (const auto& n : notes) {
                    append_log_ui(L"[launcher] パック連動同期: " + utf8_to_wide(n));
                }
            }
        }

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
        for (HWND b : owner_btns_) ::InvalidateRect(b, nullptr, FALSE);
    }

    void refresh_environment(bool load_default_cfg, bool log_details = false) {
        if (load_default_cfg) {
            profiles_ = discover_config_profiles(root_dir_);
            fs::path target = initial_config_;
            if (target.empty() && !profiles_.empty()) target = profiles_.front();
            if (!target.empty()) {
                std::string err;
                if (load_config_file(target, cfg_, &err)) {
                    sync_ui_from_config();
                    append_log_ui(L"[launcher] 設定読込: " + target.wstring());
                } else {
                    append_log_ui(L"[launcher] ERROR: " + utf8_to_wide(err));
                }
            }
        }

        // Preserve & re-select the active config profile in the dropdown (never blank out selection)
        repopulate_profile_combo(cfg_.config_path.empty() ? fs::path{} : fs::path(utf8_to_wide(cfg_.config_path)));

        env_ = detect_environment(root_dir_, &cfg_, true);

        auto short_dir = [](const fs::path& p) -> std::wstring {
            if (p.empty()) return L"未検出";
            return p.parent_path().filename().wstring();
        };
        std::wstring pack_tag = env_.has_model_pack ? (L"OK(" + env_.model_pack_path.filename().wstring() + L")") : L"未検出";
        std::wstring eng_tag  = env_.has_engine_exe ? (L"OK(" + short_dir(env_.engine_exe) + L")") : L"未検出";
        std::wstring srv_tag  = env_.has_server_py ? (L"OK(" + env_.serve_pythonpath.filename().wstring() + L")") : L"未検出";
        std::wstring gguf_tag = cfg_.native_gguf.empty() ? L"-" : (env_.has_native_gguf ? L"OK" : L"未検出");

        std::wstring env_line = L"環境診断: Engine=" + eng_tag +
                                L" | Vision=" + (env_.has_vision_exe ? L"OK" : L"未検出") +
                                L" | .venv=" + (env_.has_venv_python ? L"OK" : L"未検出") +
                                L" | Serve=" + srv_tag +
                                L" | Pack=" + pack_tag +
                                L" | GGUF=" + gguf_tag;
        set_ctrl_text(lbl_env_, env_line);

        auto mark = [](bool ok) -> const wchar_t* { return ok ? L"OK" : L"未検出"; };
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

        if (log_details) {
            append_log_ui(L"[env] Engine : " + (env_.has_engine_exe ? env_.engine_exe.wstring() : L"未検出 (" + utf8_to_wide(cfg_.exe) + L")"));
            append_log_ui(L"[env] Vision : " + (env_.has_vision_exe ? env_.vision_exe.wstring() : L"未検出"));
            append_log_ui(L"[env] Serve  : " + (env_.has_server_py ? env_.server_py.wstring() : L"未検出"));
            append_log_ui(L"[env] Pack   : " + (env_.has_model_pack ? env_.model_pack_path.wstring() : L"未検出 (" + utf8_to_wide(cfg_.pack_dir) + L")"));
            if (!cfg_.native_gguf.empty()) {
                append_log_ui(L"[env] Native : " + (env_.has_native_gguf ? env_.native_gguf_path.wstring() : L"未検出 (" + utf8_to_wide(cfg_.native_gguf) + L")"));
            }
            append_log_ui(L"[env] oneAPI : " + (env_.has_oneapi_setvars ? env_.oneapi_setvars.wstring() : L"未検出"));
        }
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
                for (int i = 0; i < 12 && !poller_stop_.load(); ++i) {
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
        sync_config_from_ui(true);
        std::string verr = validate_launcher_config(cfg_);
        if (!verr.empty()) {
            append_log_ui(L"[launcher] 設定エラー: " + utf8_to_wide(verr));
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
            return;
        }
        refresh_environment(false, false);
        if (!env_.ready_to_launch()) {
            append_log_ui(L"[launcher] ERROR: 起動に必要なファイル (architec.exe / .venv / server.py / config) が不足しています");
            return;
        }
        if (!env_.has_model_pack) {
            std::wstring msg = L"指定されたモデルパックが見つかりません (dense.bin / experts.bin 不在):\n" + utf8_to_wide(cfg_.pack_dir);
            append_log_ui(L"[launcher] ERROR: " + msg);
            ::MessageBoxW(hwnd_, msg.c_str(), L"モデルパック未検出", MB_OK | MB_ICONWARNING);
            return;
        }

        // Guard against duplicate server already listening on target port
        HealthSnapshot existing = poll_server_health(cfg_.host, cfg_.port, 350);
        if (existing.reachable) {
            std::wstring msg = L"ポート " + std::to_wstring(cfg_.port) +
                               L" で既にサーバーが稼働中です (START-HERE*.bat 等を先に停止してから起動してください)。";
            append_log_ui(L"[launcher] WARNING: " + msg);
            ::MessageBoxW(hwnd_, msg.c_str(), L"ポート使用中", MB_OK | MB_ICONWARNING);
            return;
        }

        // Write a runtime config reflecting ALL live UI edits (pack, native/ple-gguf, tokenizer, max-context, R3/R2)
        // without mutating the preserved prod-architec-*.json unless the user explicitly clicks Save.
        fs::path runtime_cfg = root_dir_ / L"logs" / L"launcher-active-config.json";
        std::string save_err;
        if (!save_config_file(runtime_cfg, cfg_, &save_err)) {
            append_log_ui(L"[launcher] ERROR: ランタイム設定書き出し失敗: " + utf8_to_wide(save_err));
            return;
        }

        // Capture full Intel oneAPI setvars.bat environment once (identical to START-HERE*.bat, zero console flash)
        if (env_.has_oneapi_setvars && oneapi_env_cache_.empty()) {
            set_ctrl_text(lbl_status_, L"状態: oneAPI ランタイム環境初期化中...");
            ::UpdateWindow(hwnd_);
            std::string env_err;
            if (capture_oneapi_setvars_env(env_.oneapi_setvars, oneapi_env_cache_, &env_err)) {
                append_log_ui(L"[launcher] oneAPI setvars.bat 環境取得完了 (" +
                              std::to_wstring(oneapi_env_cache_.size()) + L" 変数)");
            } else {
                append_log_ui(L"[launcher] WARNING: setvars.bat 環境取得失敗 (" + utf8_to_wide(env_err) +
                              L") — PATH フォールバックを使用します");
            }
        }

        auto argv = build_server_argv(env_.python_exe.wstring(), env_.server_py.wstring(),
                                      runtime_cfg.wstring(), cfg_, L"architec");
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
        if (oneapi_env_cache_.empty()) {
            for (const auto& b : collect_oneapi_runtime_bins(env_.oneapi_root)) {
                extra_paths.push_back(b.wstring());
            }
        }

        if (!cfg_.log_path.empty()) {
            fs::path base = cfg_.cwd.empty() ? root_dir_ : resolve_rel_path(root_dir_, cfg_.cwd);
            tailer_.attach(resolve_rel_path(base, cfg_.log_path), true);
        }

        active_pack_name_ = fs::path(utf8_to_wide(cfg_.pack_dir)).filename().wstring();
        append_log_ui(L"[launcher] サーバー起動: pack=" + active_pack_name_ +
                      L" | ctx=" + std::to_wstring(cfg_.max_context) +
                      L" | R3=" + utf8_to_wide(normalize_lang_guard_mode(cfg_.lang_guard_mode, cfg_.lang_guard_enabled)) +
                      L" | R2=" + (cfg_.cvec_enabled ? L"on" : L"off"));
        append_log_ui(L"[launcher] CMD: " + cmdline);

        std::string err;
        mode_ = RunMode::ServerRunning;
        set_ctrl_text(lbl_status_, L"状態: 起動中 (" + active_pack_name_ + L" ロード待機)...");
        update_option_enable_state();

        const auto* base_env_ptr = oneapi_env_cache_.empty() ? nullptr : &oneapi_env_cache_;
        bool ok = proc_.start(
            cmdline, root_dir_.wstring(), env_ov, extra_paths,
            [this](const std::wstring& ln) { enqueue_log_from_worker(ln); },
            [this](DWORD rc) {
                if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
            },
            &err, base_env_ptr);
        if (!ok) {
            mode_ = RunMode::Idle;
            set_ctrl_text(lbl_status_, L"状態: 起動失敗");
            append_log_ui(L"[launcher] ERROR: " + utf8_to_wide(err));
            update_option_enable_state();
            return;
        }
        start_health_poller(cfg_.host, cfg_.port);
        ::SetTimer(hwnd_, TIMER_TAIL_LOG, 200, nullptr);
    }

    void start_build() {
        if (mode_ != RunMode::Idle) return;
        refresh_environment(false, false);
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

    void flush_engine_log_tail() {
        auto lines = tailer_.poll();
        for (const auto& ln : lines) {
            append_log_ui(L"[engine] " + ln);
        }
    }

    void stop_current() {
        if (mode_ == RunMode::Idle) return;
        set_ctrl_text(lbl_status_, L"状態: グレースフル停止中...");
        append_log_ui(L"[launcher] 停止要求を送信しました...");
        ::KillTimer(hwnd_, TIMER_TAIL_LOG);
        stop_health_poller();
        proc_.stop(8000);
        flush_engine_log_tail();
        tailer_.detach();
        mode_ = RunMode::Idle;
        set_ctrl_text(lbl_status_, L"状態: 停止中");
        set_ctrl_text(lbl_metrics_, L"API: 停止中 | pack: - | slots: - | VRAM: - | R3: OFF | R2: OFF");
        update_option_enable_state();
        append_log_ui(L"[launcher] クリーン終了完了 (子プロセス残存 0)");
    }

    void relaunch_as_admin() {
        if (mode_ != RunMode::Idle) stop_current();
        wchar_t exe[MAX_PATH * 4]{};
        ::GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(sizeof(exe) / sizeof(exe[0])));
        HINSTANCE r = ::ShellExecuteW(hwnd_, L"runas", exe, nullptr, root_dir_.wstring().c_str(), SW_SHOWNORMAL);
        if (reinterpret_cast<INT_PTR>(r) > 32) {
            ::DestroyWindow(hwnd_);
        }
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

    void on_browse_pack_folder() {
        BROWSEINFOW bi{};
        bi.hwndOwner = hwnd_;
        bi.lpszTitle = L"モデルパックディレクトリを選択";
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        PIDLIST_ABSOLUTE pidl = ::SHBrowseForFolderW(&bi);
        if (pidl) {
            wchar_t path[MAX_PATH * 2]{};
            if (::SHGetPathFromIDListW(pidl, path)) {
                set_ctrl_text(cmb_pack_, path);
                sync_config_from_ui(true);
                refresh_environment(false, true);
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
                refresh_environment(true, true);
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
                mmi->ptMinTrackSize.x = dp(860);
                mmi->ptMinTrackSize.y = dp(640);
                return 0;
            }
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                HDC hdc = ::BeginPaint(hwnd_, &ps);
                RECT cr{};
                ::GetClientRect(hwnd_, &cr);
                ::FillRect(hdc, &cr, theme_.br_bg);

                HPEN pen = ::CreatePen(PS_SOLID, 1, theme_.border);
                HGDIOBJ old_pen = ::SelectObject(hdc, pen);
                HGDIOBJ old_br = ::SelectObject(hdc, theme_.br_card);
                HGDIOBJ old_f = ::SelectObject(hdc, font_bold_);
                ::SetBkMode(hdc, TRANSPARENT);
                ::SetTextColor(hdc, theme_.text);
                for (const auto& s : sections_) {
                    ::RoundRect(hdc, s.rc.left, s.rc.top, s.rc.right, s.rc.bottom, dp(6), dp(6));
                    RECT tr{s.rc.left + dp(10), s.rc.top + dp(4), s.rc.right - dp(10), s.rc.top + dp(22)};
                    ::DrawTextW(hdc, s.title.c_str(), static_cast<int>(s.title.size()), &tr,
                                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                }
                ::SelectObject(hdc, old_f);
                ::SelectObject(hdc, old_br);
                ::SelectObject(hdc, old_pen);
                ::DeleteObject(pen);
                ::EndPaint(hwnd_, &ps);
                return 0;
            }
            case WM_DRAWITEM:
                draw_owner_button(reinterpret_cast<const DRAWITEMSTRUCT*>(lp));
                return TRUE;
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLORBTN: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                HWND ctrl = reinterpret_cast<HWND>(lp);
                if (ctrl == edt_log_) {
                    ::SetTextColor(hdc, theme_.text);
                    ::SetBkColor(hdc, theme_.log_bg);
                    return reinterpret_cast<LRESULT>(theme_.br_log);
                }
                const bool card = is_on_card(ctrl);
                const bool muted = (ctrl == lbl_metrics_ || ctrl == lbl_env_ || ctrl == lbl_toolchain_);
                ::SetTextColor(hdc, muted ? theme_.muted : theme_.text);
                ::SetBkColor(hdc, card ? theme_.card : theme_.bg);
                return reinterpret_cast<LRESULT>(card ? theme_.br_card : theme_.br_bg);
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
                ::SetBkColor(hdc, theme_.input_bg);
                return reinterpret_cast<LRESULT>(theme_.br_input);
            }
            case WM_TIMER: {
                if (wp == TIMER_TAIL_LOG) {
                    flush_engine_log_tail();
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
                        set_ctrl_text(lbl_status_, L"状態: 稼働中 (READY / " + active_pack_name_ + L")");
                    } else if (s.reachable) {
                        set_ctrl_text(lbl_status_, L"状態: 起動中 (" + active_pack_name_ + L" loading...)");
                    }
                    std::wstring host_disp = utf8_to_wide(cfg_.host == "0.0.0.0" ? "127.0.0.1" : cfg_.host);
                    wchar_t mbuf[512];
                    std::swprintf(mbuf, 512,
                                  L"API: http://%ls:%d/v1 | pack=%ls | slots=%lld | VRAM=%lld MiB | tok/s=%.1f | R3=%ls | R2=%ls(%.2g) | kw=%lld",
                                  host_disp.c_str(), cfg_.port,
                                  active_pack_name_.c_str(),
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
                flush_engine_log_tail();
                tailer_.detach();
                mode_ = RunMode::Idle;
                if (prev == RunMode::Building) {
                    if (rc == 0) {
                        ::SendMessageW(prg_build_, PBM_SETPOS, 100, 0);
                        set_ctrl_text(lbl_status_, L"状態: ビルド完了 (OK)");
                        append_log_ui(L"[build] ビルド成功 (exit=0)。環境を再検出します...");
                        refresh_environment(false, true);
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
                    case IDC_BTN_RESCAN:
                        sync_config_from_ui(true);
                        refresh_environment(false, true);
                        break;
                    case IDC_BTN_ADMIN:
                        relaunch_as_admin();
                        break;
                    case IDC_BTN_THEME:
                        apply_theme(!theme_.dark);
                        break;
                    case IDC_CMB_PROFILE:
                        if (code == CBN_SELCHANGE) {
                            int idx = static_cast<int>(::SendMessageW(cmb_profile_, CB_GETCURSEL, 0, 0));
                            if (idx >= 0 && static_cast<size_t>(idx) < profiles_.size()) {
                                std::string err;
                                if (load_config_file(profiles_[idx], cfg_, &err)) {
                                    sync_ui_from_config();
                                    refresh_environment(false, true);
                                    append_log_ui(L"[launcher] プロファイル切替: " + profiles_[idx].filename().wstring());
                                }
                            }
                        }
                        break;
                    case IDC_CMB_PACK:
                        if (code == CBN_SELCHANGE) {
                            int idx = static_cast<int>(::SendMessageW(cmb_pack_, CB_GETCURSEL, 0, 0));
                            if (idx >= 0 && static_cast<size_t>(idx) < packs_.size()) {
                                set_ctrl_text(cmb_pack_, packs_[idx].wstring());
                                sync_config_from_ui(true);
                                refresh_environment(false, true);
                                append_log_ui(L"[launcher] モデルパック選択: " + packs_[idx].filename().wstring());
                            }
                        } else if (code == CBN_KILLFOCUS) {
                            sync_config_from_ui(true);
                            refresh_environment(false, false);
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
                                refresh_environment(false, true);
                                append_log_ui(L"[launcher] 設定読込: " + std::wstring(buf));
                            } else {
                                ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"読込失敗", MB_OK | MB_ICONERROR);
                            }
                        }
                        break;
                    }
                    case IDC_BTN_SAVE_CFG: {
                        sync_config_from_ui(true);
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
                            refresh_environment(false, false);
                            append_log_ui(L"[launcher] 設定保存完了: " + dst.wstring());
                        } else {
                            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"保存失敗", MB_OK | MB_ICONERROR);
                        }
                        break;
                    }
                    case IDC_BTN_BROWSE_PACK: on_browse_pack_folder(); break;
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
    HWND hovered_btn_ = nullptr;
    HFONT font_ui_ = nullptr;
    HFONT font_bold_ = nullptr;
    HFONT font_mono_ = nullptr;
    ThemePalette theme_;

    std::vector<SectionBox> sections_;
    std::vector<HWND> card_ctrls_;
    std::vector<HWND> owner_btns_;
    std::vector<HWND> checkboxes_;
    std::vector<HWND> edits_;
    std::vector<HWND> combos_;

    // Controls
    HWND btn_start_ = nullptr, btn_stop_ = nullptr, btn_build_ = nullptr, btn_rescan_ = nullptr;
    HWND btn_admin_ = nullptr, btn_theme_ = nullptr;
    HWND lbl_status_ = nullptr, lbl_metrics_ = nullptr, lbl_env_ = nullptr;
    HWND lbl_prof_ = nullptr, cmb_profile_ = nullptr, btn_open_cfg_ = nullptr, btn_save_cfg_ = nullptr;
    HWND lbl_host_ = nullptr, edt_host_ = nullptr, lbl_port_ = nullptr, edt_port_ = nullptr;
    HWND lbl_ctx_ = nullptr, cmb_ctx_ = nullptr, lbl_kw_s_ = nullptr, edt_kw_s_ = nullptr;
    HWND lbl_pack_ = nullptr, cmb_pack_ = nullptr, btn_pack_ = nullptr;
    HWND chk_lg_en_ = nullptr, lbl_lg_mode_ = nullptr, cmb_lg_mode_ = nullptr;
    HWND chk_cv_en_ = nullptr, lbl_cv_path_ = nullptr, edt_cv_path_ = nullptr, btn_cv_browse_ = nullptr;
    HWND lbl_cv_scale_ = nullptr, edt_cv_scale_ = nullptr, cmb_cv_mode_ = nullptr, cmb_cv_dir_ = nullptr;
    HWND lbl_preset_ = nullptr, cmb_preset_ = nullptr, chk_auto_start_ = nullptr;
    HWND prg_build_ = nullptr, lbl_toolchain_ = nullptr;
    HWND chk_filter_kw_ = nullptr, chk_autoscroll_ = nullptr, lbl_kw_count_ = nullptr;
    HWND btn_save_log_ = nullptr, btn_clear_log_ = nullptr, edt_log_ = nullptr;

    // State
    LauncherConfig cfg_;
    EnvironmentStatus env_;
    std::vector<fs::path> profiles_;
    std::vector<fs::path> packs_;
    std::map<std::wstring, std::wstring> oneapi_env_cache_;
    std::wstring active_pack_name_;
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
