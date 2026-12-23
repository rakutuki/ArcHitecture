// Origin: own (ArcHitecture)
// SPDX-License-Identifier: MIT
// Pure Win32 API GUI Launcher v1.3.0 (C++20, zero external dependencies, zero external DLLs).
// Features:
//   - Clean 4-tab Owner-Draw layout (Main / Advanced / Environment & Build / Conversations) with seamless Dark/Light theme
//   - Strict running-state input locking (all non-runtime-mutable settings disabled while server/build runs)
//   - Protected production profiles (user saves go to config/architec-user.json; prod-architec-*.json untouched)
//   - Default <AppRoot>/models root (user-configurable & persisted in config/launcher-prefs.json)
//   - Hidden keepwarm (internally preserved at 25s to prevent Intel Arc 60s offload DRAM OOM)
//   - Verified-model simple Control Vector preset (IQ3_S normal / UD-IQ4_XS normal; zero bundled .gguf)
//   - ArcHitecture-H build presets (generic x86-64-v3 default / Zen 5 native) + host CPU ISA diagnostics (CPUID/XCR0)
//   - Clean engine log prefix display ("architec:") & keepwarm 4-line filter
//   - Wave 2-C2: saved-conversation list/delete (GET/DELETE /v1/conversations, confirm dialog) and
//     4-model onboarding from the Environment tab (tools/prepare_model.py with progress, disk check, safe cancel)
#pragma once

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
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
#include <chrono>
#include <cmath>
#include <cstring>
#include <cwctype>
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

namespace archi::launcher::ui {

namespace fs = std::filesystem;

constexpr UINT WM_APP_LOG_READY   = WM_APP + 101;
constexpr UINT WM_APP_HEALTH_UP   = WM_APP + 102;
constexpr UINT WM_APP_PROC_EXITED = WM_APP + 103;
constexpr UINT WM_APP_CONV_LOADED  = WM_APP + 104;
constexpr UINT WM_APP_CONV_DELETED = WM_APP + 105;
constexpr UINT_PTR TIMER_TAIL_LOG   = 1001;
constexpr UINT_PTR TIMER_SMOKE_EXIT = 1002;

enum ControlId : int {
    // Header & Tabs
    IDC_BTN_THEME       = 1001,
    IDC_TAB_MAIN        = 1002,
    IDC_TAB_ADV         = 1003,
    IDC_TAB_ENV         = 1004,
    IDC_TAB_CONV        = 1005,

    // Tab 1: Main
    IDC_BTN_START       = 1101,
    IDC_BTN_STOP        = 1102,
    IDC_BTN_COPY_URL    = 1115,
    IDC_CHK_EPHEMERAL   = 1116,
    IDC_LBL_HW_BANNER   = 1117,
    IDC_CMB_FACTORY_PROFILE  = 1118,
    IDC_CMB_PERSONAL_PROFILE = 1119,
    IDC_BTN_PERSONAL_NEW     = 1120,
    IDC_BTN_PERSONAL_OVERWRITE = 1121,
    IDC_BTN_PERSONAL_DELETE  = 1122,
    IDC_CMB_DS4_SPEED   = 1123,
    IDC_BTN_DS4_GUIDE   = 1124,
    IDC_CMB_TEMP        = 1125,
    IDC_CMB_REASONING   = 1126,
    IDC_CMB_M5_PROFILE  = 1127,
    IDC_CMB_PACK        = 1103,
    IDC_EDT_HOST        = 1104,
    IDC_EDT_PORT        = 1105,
    IDC_CMB_CTX         = 1106,
    IDC_CMB_MEM_PROFILE = 1114,
    IDC_CHK_LG_EN       = 1107,
    IDC_CHK_CV_EN       = 1108,
    IDC_CHK_FILTER_KW   = 1109,
    IDC_CHK_AUTOSCROLL  = 1110,
    IDC_BTN_SAVE_LOG    = 1111,
    IDC_BTN_CLEAR_LOG   = 1112,
    IDC_EDT_LOG         = 1113,

    // Tab 2: Advanced
    IDC_EDT_MODELS_ROOT = 1201,
    IDC_BTN_MODELS_DIR  = 1202,
    IDC_BTN_BROWSE_PACK = 1203,
    IDC_CMB_PROFILE     = 1204,
    IDC_BTN_OPEN_CFG    = 1205,
    IDC_BTN_SAVE_USER   = 1206,
    IDC_BTN_SAVE_AS     = 1207,
    IDC_CMB_LG_MODE     = 1208,
    IDC_CHK_CV_PRESET   = 1209,
    IDC_EDT_CV_PATH     = 1210,
    IDC_BTN_BROWSE_CV   = 1211,
    IDC_EDT_CV_SCALE    = 1212,
    IDC_CMB_CV_MODE     = 1213,
    IDC_CMB_CV_DIR      = 1214,
    IDC_CHK_LOOP_EN     = 1215,
    IDC_CMB_LOOP_MODE   = 1216,
    IDC_EDT_LOOP_ADAPTER = 1217,
    IDC_BTN_BROWSE_LOOP = 1218,
    IDC_CMB_CV_CALIB_PRESET = 1219,
    IDC_BTN_CV_CALIB        = 1220,
    IDC_PRG_CV_CALIB        = 1221,
    IDC_LBL_CV_CALIB_STATUS = 1222,

    // Tab 3: Environment & Build
    IDC_EDT_ENV_DETAIL  = 1301,
    IDC_BTN_RESCAN      = 1302,
    IDC_BTN_ADMIN       = 1303,
    IDC_CMB_PRESET      = 1304,
    IDC_CHK_AUTO_START  = 1305,
    IDC_BTN_BUILD       = 1306,
    IDC_PRG_BUILD       = 1307,
    IDC_CMB_ONBOARD_MODEL = 1308,
    IDC_BTN_MODEL_SETUP = 1309,
    IDC_BTN_MODEL_CANCEL = 1310,
    IDC_LBL_MODEL_STATUS = 1311,

    // Tab 4: Conversations
    IDC_BTN_CONV_REFRESH = 1401,
    IDC_BTN_CONV_DELETE  = 1402,
    IDC_LST_CONV         = 1403,
};

enum class RunMode { Idle, ServerRunning, Building, ModelSetup, CvecCalibrate };

// State shared with detached worker threads (never touches LauncherWindow: safe after window destruction).
struct ConvShared {
    std::mutex mu;
    bool fetch_busy = false;
    bool has_snapshot = false;
    ConversationListSnapshot snapshot;
    bool delete_busy = false;
    bool has_delete = false;
    std::string delete_id;
    std::string delete_err;
    bool delete_ok = false;
    int delete_status = 0;
};

struct ThemeColors {
    bool dark = false;
    COLORREF bg           = RGB(243, 245, 248);
    COLORREF card         = RGB(255, 255, 255);
    COLORREF border       = RGB(208, 215, 224);
    COLORREF input_bg     = RGB(255, 255, 255);
    COLORREF log_bg       = RGB(248, 250, 252);
    COLORREF text         = RGB(24, 28, 34);
    COLORREF muted        = RGB(96, 106, 120);
    COLORREF btn_bg       = RGB(234, 238, 244);
    COLORREF btn_hover    = RGB(220, 227, 236);
    COLORREF btn_disabled = RGB(242, 244, 247);
    COLORREF accent_bg    = RGB(22, 118, 210);
    COLORREF accent_hover = RGB(18, 98, 178);
    COLORREF danger_bg    = RGB(196, 52, 52);
    COLORREF danger_hover = RGB(168, 40, 40);
    COLORREF ok_text      = RGB(16, 124, 52);
    COLORREF warn_text    = RGB(180, 96, 8);
    COLORREF crit_text    = RGB(180, 28, 28);
    COLORREF warn_bg      = RGB(255, 246, 224);
    COLORREF crit_bg      = RGB(255, 232, 232);
    HBRUSH br_bg          = nullptr;
    HBRUSH br_card        = nullptr;
    HBRUSH br_input       = nullptr;
    HBRUSH br_log         = nullptr;
    HBRUSH br_warn        = nullptr;
    HBRUSH br_crit        = nullptr;

    void reset(bool is_dark) {
        if (br_bg) ::DeleteObject(br_bg);
        if (br_card) ::DeleteObject(br_card);
        if (br_input) ::DeleteObject(br_input);
        if (br_log) ::DeleteObject(br_log);
        if (br_warn) ::DeleteObject(br_warn);
        if (br_crit) ::DeleteObject(br_crit);
        dark = is_dark;
        if (dark) {
            bg           = RGB(24, 26, 30);
            card         = RGB(34, 38, 44);
            border       = RGB(64, 70, 82);
            input_bg     = RGB(44, 49, 58);
            log_bg       = RGB(18, 20, 24);
            text         = RGB(236, 240, 245);
            muted        = RGB(154, 162, 174);
            btn_bg       = RGB(52, 58, 68);
            btn_hover    = RGB(68, 76, 88);
            btn_disabled = RGB(38, 42, 49);
            accent_bg    = RGB(38, 132, 226);
            accent_hover = RGB(56, 148, 238);
            danger_bg    = RGB(198, 56, 56);
            danger_hover = RGB(218, 72, 72);
            ok_text      = RGB(92, 212, 132);
            warn_text    = RGB(240, 178, 64);
            crit_text    = RGB(255, 118, 118);
            warn_bg      = RGB(64, 48, 20);
            crit_bg      = RGB(74, 28, 30);
        } else {
            bg           = RGB(243, 245, 248);
            card         = RGB(255, 255, 255);
            border       = RGB(208, 215, 224);
            input_bg     = RGB(255, 255, 255);
            log_bg       = RGB(248, 250, 252);
            text         = RGB(24, 28, 34);
            muted        = RGB(96, 106, 120);
            btn_bg       = RGB(234, 238, 244);
            btn_hover    = RGB(220, 227, 236);
            btn_disabled = RGB(242, 244, 247);
            accent_bg    = RGB(22, 118, 210);
            accent_hover = RGB(18, 98, 178);
            danger_bg    = RGB(196, 52, 52);
            danger_hover = RGB(168, 40, 40);
            ok_text      = RGB(16, 124, 52);
            warn_text    = RGB(168, 86, 4);
            crit_text    = RGB(180, 28, 28);
            warn_bg      = RGB(255, 246, 224);
            crit_bg      = RGB(255, 232, 232);
        }
        br_bg    = ::CreateSolidBrush(bg);
        br_card  = ::CreateSolidBrush(card);
        br_input = ::CreateSolidBrush(input_bg);
        br_log   = ::CreateSolidBrush(log_bg);
        br_warn  = ::CreateSolidBrush(warn_bg);
        br_crit  = ::CreateSolidBrush(crit_bg);
    }

    ~ThemeColors() {
        if (br_bg) ::DeleteObject(br_bg);
        if (br_card) ::DeleteObject(br_card);
        if (br_input) ::DeleteObject(br_input);
        if (br_log) ::DeleteObject(br_log);
        if (br_warn) ::DeleteObject(br_warn);
        if (br_crit) ::DeleteObject(br_crit);
    }
};

struct SectionCard {
    RECT rc{};
    std::wstring title;
};

inline bool system_prefers_dark_mode() {
    HKEY hKey = nullptr;
    DWORD val = 1;
    DWORD sz = sizeof(val);
    if (::RegOpenKeyExW(HKEY_CURRENT_USER,
                        L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                        0, KEY_READ, &hKey) == ERROR_SUCCESS) {
        ::RegQueryValueExW(hKey, L"AppsUseLightTheme", nullptr, nullptr, reinterpret_cast<LPBYTE>(&val), &sz);
        ::RegCloseKey(hKey);
    }
    return val == 0;
}

inline void apply_window_dark_titlebar(HWND hwnd, bool dark) {
    BOOL d = dark ? TRUE : FALSE;
    ::DwmSetWindowAttribute(hwnd, 20 /*DWMWA_USE_IMMERSIVE_DARK_MODE*/, &d, sizeof(d));
    ::DwmSetWindowAttribute(hwnd, 19 /*pre-20H1 fallback*/, &d, sizeof(d));
}

class LauncherWindow {
public:
    LauncherWindow(fs::path root_dir, fs::path initial_config = {}, int smoke_exit_ms = 0)
        : root_dir_(std::move(root_dir)),
          initial_config_(std::move(initial_config)),
          smoke_exit_ms_(smoke_exit_ms) {
        theme_.reset(system_prefers_dark_mode());
        load_launcher_prefs(root_dir_, prefs_);
    }

    ~LauncherWindow() {
        alive_->store(false);
        stop_health_poller();
        proc_.stop(3000);
        if (font_ui_) ::DeleteObject(font_ui_);
        if (font_bold_) ::DeleteObject(font_bold_);
        if (font_mono_) ::DeleteObject(font_mono_);
    }

    int run(HINSTANCE hInst, int nCmdShow) {
        INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_STANDARD_CLASSES | ICC_PROGRESS_CLASS | ICC_BAR_CLASSES};
        ::InitCommonControlsEx(&icc);

        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &LauncherWindow::wnd_proc_thunk;
        wc.hInstance = hInst;
        wc.hIcon = static_cast<HICON>(::LoadImageW(
            hInst, MAKEINTRESOURCEW(101), IMAGE_ICON,
            ::GetSystemMetrics(SM_CXICON), ::GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR));
        wc.hIconSm = static_cast<HICON>(::LoadImageW(
            hInst, MAKEINTRESOURCEW(101), IMAGE_ICON,
            ::GetSystemMetrics(SM_CXSMICON), ::GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR));
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = L"ArcHitectureLauncherWndV12";
        ::RegisterClassExW(&wc);

        int init_w = dp(1040);
        int init_h = dp(820);
        hwnd_ = ::CreateWindowExW(
            0, wc.lpszClassName,
            L"ArcHitecture Launcher",
            WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
            CW_USEDEFAULT, CW_USEDEFAULT, init_w, init_h,
            nullptr, nullptr, hInst, this);
        if (!hwnd_) return 1;

        apply_window_dark_titlebar(hwnd_, theme_.dark);
        ::ShowWindow(hwnd_, nCmdShow);
        ::UpdateWindow(hwnd_);

        MSG msg{};
        while (::GetMessageW(&msg, nullptr, 0, 0) > 0) {
            ::TranslateMessage(&msg);
            ::DispatchMessageW(&msg);
        }
        return static_cast<int>(msg.wParam);
    }

private:
    fs::path root_dir_;
    fs::path initial_config_;
    int smoke_exit_ms_ = 0;

    HWND hwnd_ = nullptr;
    int dpi_ = 96;
    HFONT font_ui_ = nullptr;
    HFONT font_bold_ = nullptr;
    HFONT font_mono_ = nullptr;
    ThemeColors theme_;

    RunMode mode_ = RunMode::Idle;
    int active_tab_ = 0;  // 0=Main, 1=Advanced, 2=Env/Build, 3=Conversations

    // Conversation tab async state: workers capture only these shared_ptrs + the HWND value.
    std::shared_ptr<std::atomic<bool>> alive_ = std::make_shared<std::atomic<bool>>(true);
    std::shared_ptr<ConvShared> conv_shared_ = std::make_shared<ConvShared>();
    std::vector<ConversationItem> conv_items_;

    // Model onboarding (RunMode::ModelSetup) state
    bool model_cancel_requested_ = false;
    int model_last_logged_bucket_ = -1;
    std::string model_running_id_;

    // Self-calibrated Control Vector (RunMode::CvecCalibrate) state
    bool cvec_cancel_requested_ = false;
    bool cvec_auto_start_after_ = false;
    std::string cvec_calib_preset_running_;
    fs::path cvec_calib_out_path_;
    int cvec_calib_phase_ = 0;      // 0 = single mode / unknown, 1 = Direct Mode tap, 2 = Thinking Mode tap
    int cvec_calib_last_pct_ = 0;   // keeps the progress bar monotonic

    // Rank-2 live status (single scale input; the second scale is derived from the GGUF ratio)
    std::wstring cvec_info_base_;
    int ui_programmatic_depth_ = 0;
    fs::path cvec_insp_path_;
    fs::file_time_type cvec_insp_mtime_{};
    bool cvec_insp_valid_ = false;
    CvecGgufInspectResult cvec_insp_cache_;

    LauncherPrefs prefs_;
    LauncherConfig cfg_;
    VerifiedCvecPreset cvec_preset_;
    EnvironmentStatus env_;
    HardwareSnapshot hw_snap_;
    HardwareDiagnosis hw_diag_;
    std::vector<fs::path> profiles_;
    std::vector<fs::path> personal_profiles_;
    std::vector<fs::path> packs_;
    bool warned_abl_pack_ = false;
    std::map<std::wstring, std::wstring> cached_setvars_env_;
    bool setvars_captured_ = false;

    ManagedProcess proc_;
    LogRingBuffer log_buf_{4000};
    LogFileTailer tailer_;

    std::mutex log_q_mu_;
    std::deque<std::wstring> log_q_;
    std::mutex health_mu_;
    HealthSnapshot latest_health_;
    std::atomic<bool> poller_stop_{false};
    std::thread poller_thread_;

    // Header & Tab bar
    HWND lbl_status_ = nullptr;
    HWND lbl_metrics_ = nullptr;
    HWND btn_theme_ = nullptr;
    HWND btn_tab_main_ = nullptr;
    HWND btn_tab_adv_ = nullptr;
    HWND btn_tab_env_ = nullptr;
    HWND btn_tab_conv_ = nullptr;

    // Tab 1: Main
    HWND btn_start_ = nullptr;
    HWND btn_stop_ = nullptr;
    HWND btn_copy_url_ = nullptr;
    HWND lbl_lock_hint_ = nullptr;
    HWND lbl_hw_banner_ = nullptr;
    HWND lbl_factory_ = nullptr;
    HWND cmb_factory_ = nullptr;
    HWND btn_ds4_guide_ = nullptr;
    HWND lbl_personal_ = nullptr;
    HWND cmb_personal_ = nullptr;
    HWND btn_personal_new_ = nullptr;
    HWND btn_personal_overwrite_ = nullptr;
    HWND btn_personal_delete_ = nullptr;
    HWND lbl_pack_ = nullptr;
    HWND cmb_pack_ = nullptr;
    HWND lbl_ds4_speed_ = nullptr;
    HWND cmb_ds4_speed_ = nullptr;
    HWND lbl_m5_profile_ = nullptr;
    HWND cmb_m5_profile_ = nullptr;
    HWND lbl_host_ = nullptr;
    HWND edt_host_ = nullptr;
    HWND lbl_port_ = nullptr;
    HWND edt_port_ = nullptr;
    HWND lbl_ctx_ = nullptr;
    HWND cmb_ctx_ = nullptr;
    HWND lbl_mem_ = nullptr;
    HWND cmb_mem_ = nullptr;
    HWND lbl_mem_diag_ = nullptr;
    HWND lbl_temp_ = nullptr;
    HWND cmb_temp_ = nullptr;
    HWND lbl_reasoning_ = nullptr;
    HWND cmb_reasoning_ = nullptr;
    HWND chk_lg_en_ = nullptr;
    HWND lbl_lg_badge_ = nullptr;
    HWND chk_ephemeral_ = nullptr;
    bool active_run_ephemeral_ = false;
    bool reasoning_combo_is_m5_ = false;
    bool active_m5_first_pack_build_ = false;
    bool active_m5_pack_cache_hit_ = false;
    HWND chk_filter_kw_ = nullptr;
    HWND lbl_kw_count_ = nullptr;
    HWND chk_autoscroll_ = nullptr;
    HWND btn_save_log_ = nullptr;
    HWND btn_clear_log_ = nullptr;
    HWND edt_log_ = nullptr;

    // Tab 2: Advanced
    HWND lbl_models_root_ = nullptr;
    HWND edt_models_root_ = nullptr;
    HWND btn_models_dir_ = nullptr;
    HWND btn_browse_pack_ = nullptr;
    HWND lbl_profile_ = nullptr;
    HWND cmb_profile_ = nullptr;
    HWND btn_open_cfg_ = nullptr;
    HWND btn_save_user_ = nullptr;
    HWND btn_save_as_ = nullptr;
    HWND lbl_save_note_ = nullptr;
    HWND lbl_lg_mode_ = nullptr;
    HWND cmb_lg_mode_ = nullptr;
    HWND lbl_lg_desc_ = nullptr;
    HWND chk_cv_en_ = nullptr;
    HWND lbl_cv_model_info_ = nullptr;
    HWND chk_cv_preset_ = nullptr;
    HWND lbl_cv_path_ = nullptr;
    HWND edt_cv_path_ = nullptr;
    HWND btn_cv_browse_ = nullptr;
    HWND lbl_cv_scale_ = nullptr;
    HWND edt_cv_scale_ = nullptr;
    HWND lbl_cv_mode_ = nullptr;
    HWND cmb_cv_mode_ = nullptr;
    HWND lbl_cv_dir_ = nullptr;
    HWND cmb_cv_dir_ = nullptr;
    HWND lbl_cv_calib_ = nullptr;
    HWND cmb_cv_calib_preset_ = nullptr;
    HWND btn_cv_calib_ = nullptr;
    HWND prg_cv_calib_ = nullptr;
    HWND lbl_cv_calib_status_ = nullptr;
    HWND chk_loop_en_ = nullptr;
    HWND cmb_loop_mode_ = nullptr;
    HWND edt_loop_adapter_ = nullptr;
    HWND btn_loop_browse_ = nullptr;

    // Tab 3: Environment & Build
    HWND lbl_env_summary_ = nullptr;
    HWND edt_env_detail_ = nullptr;
    HWND btn_rescan_ = nullptr;
    HWND btn_admin_ = nullptr;
    HWND lbl_toolchain_ = nullptr;
    HWND lbl_preset_ = nullptr;
    HWND cmb_preset_ = nullptr;
    HWND chk_auto_start_ = nullptr;
    HWND btn_build_ = nullptr;
    HWND prg_build_ = nullptr;
    HWND lbl_onboard_ = nullptr;
    HWND cmb_onboard_ = nullptr;
    HWND btn_model_setup_ = nullptr;
    HWND btn_model_cancel_ = nullptr;
    HWND lbl_model_status_ = nullptr;

    // Tab 4: Conversations
    HWND lbl_conv_summary_ = nullptr;
    HWND btn_conv_refresh_ = nullptr;
    HWND btn_conv_delete_ = nullptr;
    HWND lst_conv_ = nullptr;

    std::vector<HWND> tab_main_ctrls_;
    std::vector<HWND> tab_adv_ctrls_;
    std::vector<HWND> tab_env_ctrls_;
    std::vector<HWND> tab_conv_ctrls_;
    std::vector<HWND> card_statics_;
    std::vector<HWND> card_checks_;
    std::vector<HWND> edits_;
    std::vector<HWND> combos_;
    std::vector<HWND> owner_btns_;
    std::vector<SectionCard> sections_;
    HWND hovered_btn_ = nullptr;

    int dp(int px) const { return ::MulDiv(px, dpi_, 96); }

    static LRESULT CALLBACK wnd_proc_thunk(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        LauncherWindow* self = nullptr;
        if (msg == WM_NCCREATE) {
            auto* cs = reinterpret_cast<CREATESTRUCTW*>(lp);
            self = reinterpret_cast<LauncherWindow*>(cs->lpCreateParams);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
            self->hwnd_ = hwnd;
        } else {
            self = reinterpret_cast<LauncherWindow*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        return self ? self->handle_message(msg, wp, lp) : ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    static LRESULT CALLBACK btn_hover_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp,
                                           UINT_PTR, DWORD_PTR dwRefData) {
        auto* self = reinterpret_cast<LauncherWindow*>(dwRefData);
        if (msg == WM_MOUSEMOVE) {
            if (self && self->hovered_btn_ != hwnd) {
                self->hovered_btn_ = hwnd;
                TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd, 0};
                ::TrackMouseEvent(&tme);
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
        } else if (msg == WM_MOUSELEAVE) {
            if (self && self->hovered_btn_ == hwnd) {
                self->hovered_btn_ = nullptr;
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
        }
        return ::DefSubclassProc(hwnd, msg, wp, lp);
    }

    HWND make_ctrl(const wchar_t* cls, const wchar_t* text, DWORD style, int id,
                   DWORD ex_style = 0, HFONT font = nullptr, std::vector<HWND>* tab_group = nullptr) {
        HWND h = ::CreateWindowExW(ex_style, cls, text, WS_CHILD | WS_VISIBLE | style,
                                   0, 0, 10, 10, hwnd_,
                                   reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
                                   ::GetModuleHandleW(nullptr), nullptr);
        ::SendMessageW(h, WM_SETFONT, reinterpret_cast<WPARAM>(font ? font : font_ui_), TRUE);
        if (tab_group) tab_group->push_back(h);
        return h;
    }

    HWND make_owner_btn(const wchar_t* text, int id, std::vector<HWND>* tab_group = nullptr) {
        HWND h = make_ctrl(L"BUTTON", text, BS_OWNERDRAW | WS_TABSTOP, id, 0, font_ui_, tab_group);
        owner_btns_.push_back(h);
        ::SetWindowSubclass(h, &LauncherWindow::btn_hover_proc, 1, reinterpret_cast<DWORD_PTR>(this));
        return h;
    }

    HWND make_check(const wchar_t* text, int id, std::vector<HWND>* tab_group = nullptr) {
        HWND h = make_ctrl(L"BUTTON", text, BS_AUTOCHECKBOX | WS_TABSTOP, id, 0, font_ui_, tab_group);
        ::SetWindowTheme(h, L"", L"");
        card_checks_.push_back(h);
        return h;
    }

    HWND make_card_label(const wchar_t* text, std::vector<HWND>* tab_group = nullptr, HFONT f = nullptr) {
        HWND h = make_ctrl(L"STATIC", text, SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS, 0, 0, f ? f : font_ui_, tab_group);
        card_statics_.push_back(h);
        return h;
    }

    HWND make_edit(const wchar_t* text, DWORD extra_style, int id, std::vector<HWND>* tab_group = nullptr, HFONT f = nullptr) {
        HWND h = make_ctrl(L"EDIT", text, ES_AUTOHSCROLL | WS_BORDER | WS_TABSTOP | extra_style, id, 0, f ? f : font_ui_, tab_group);
        edits_.push_back(h);
        return h;
    }

    HWND make_combo(DWORD extra_style, int id, std::vector<HWND>* tab_group = nullptr) {
        HWND h = make_ctrl(L"COMBOBOX", L"", CBS_AUTOHSCROLL | WS_VSCROLL | WS_TABSTOP | extra_style, id, 0, font_ui_, tab_group);
        combos_.push_back(h);
        return h;
    }

    std::wstring get_ctrl_text(HWND h) const {
        if (!h) return {};
        int len = ::GetWindowTextLengthW(h);
        if (len <= 0) return {};
        std::wstring s(static_cast<size_t>(len), L'\0');
        ::GetWindowTextW(h, s.data(), len + 1);
        return s;
    }

    void set_ctrl_text(HWND h, const std::wstring& s) {
        if (h) ::SetWindowTextW(h, s.c_str());
    }

    bool is_tab_button(HWND h) const {
        return h == btn_tab_main_ || h == btn_tab_adv_ || h == btn_tab_env_ || h == btn_tab_conv_;
    }

    bool is_active_tab_button(HWND h) const {
        return (active_tab_ == 0 && h == btn_tab_main_) ||
               (active_tab_ == 1 && h == btn_tab_adv_) ||
               (active_tab_ == 2 && h == btn_tab_env_) ||
               (active_tab_ == 3 && h == btn_tab_conv_);
    }

    void draw_owner_button(const DRAWITEMSTRUCT* dis) {
        HDC hdc = dis->hDC;
        RECT rc = dis->rcItem;
        HWND h = dis->hwndItem;
        const bool disabled = (dis->itemState & ODS_DISABLED) != 0;
        const bool pressed  = (dis->itemState & ODS_SELECTED) != 0;
        const bool hovered  = (hovered_btn_ == h) && !disabled;

        if (is_tab_button(h)) {
            const bool act = is_active_tab_button(h);
            COLORREF bg = act ? theme_.card : (hovered ? theme_.btn_hover : theme_.bg);
            HBRUSH br = ::CreateSolidBrush(bg);
            ::FillRect(hdc, &rc, br);
            ::DeleteObject(br);

            HPEN pen = ::CreatePen(PS_SOLID, 1, theme_.border);
            HGDIOBJ op = ::SelectObject(hdc, pen);
            ::MoveToEx(hdc, rc.left, rc.bottom - 1, nullptr);
            ::LineTo(hdc, rc.right, rc.bottom - 1);
            ::SelectObject(hdc, op);
            ::DeleteObject(pen);

            if (act) {
                RECT bar{rc.left + dp(6), rc.bottom - dp(3), rc.right - dp(6), rc.bottom};
                HBRUSH abr = ::CreateSolidBrush(theme_.accent_bg);
                ::FillRect(hdc, &bar, abr);
                ::DeleteObject(abr);
            }

            std::wstring txt = get_ctrl_text(h);
            ::SetBkMode(hdc, TRANSPARENT);
            ::SetTextColor(hdc, act ? theme_.text : theme_.muted);
            HGDIOBJ of = ::SelectObject(hdc, act ? font_bold_ : font_ui_);
            ::DrawTextW(hdc, txt.c_str(), static_cast<int>(txt.size()), &rc,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            ::SelectObject(hdc, of);
            return;
        }

        const bool is_accent = (h == btn_start_ || h == btn_build_ || h == btn_model_setup_ ||
                                (h == btn_cv_calib_ && mode_ != RunMode::CvecCalibrate));
        const bool is_danger = (h == btn_stop_ || h == btn_conv_delete_ || h == btn_model_cancel_ ||
                                h == btn_personal_delete_ ||
                                (h == btn_cv_calib_ && mode_ == RunMode::CvecCalibrate));

        COLORREF bg = theme_.btn_bg;
        COLORREF fg = theme_.text;
        COLORREF brd = theme_.border;

        if (disabled) {
            bg = theme_.btn_disabled;
            fg = theme_.muted;
        } else if (is_accent) {
            bg = (hovered || pressed) ? theme_.accent_hover : theme_.accent_bg;
            fg = RGB(255, 255, 255);
            brd = bg;
        } else if (is_danger) {
            bg = (hovered || pressed) ? theme_.danger_hover : theme_.danger_bg;
            fg = RGB(255, 255, 255);
            brd = bg;
        } else if (hovered || pressed) {
            bg = theme_.btn_hover;
        }

        HBRUSH fill = ::CreateSolidBrush(bg);
        HPEN pen = ::CreatePen(PS_SOLID, 1, brd);
        HGDIOBJ old_br = ::SelectObject(hdc, fill);
        HGDIOBJ old_pen = ::SelectObject(hdc, pen);
        ::FillRect(hdc, &rc, theme_.br_card);
        ::RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, dp(5), dp(5));
        ::SelectObject(hdc, old_br);
        ::SelectObject(hdc, old_pen);
        ::DeleteObject(fill);
        ::DeleteObject(pen);

        std::wstring txt = get_ctrl_text(h);
        ::SetBkMode(hdc, TRANSPARENT);
        ::SetTextColor(hdc, fg);
        HGDIOBJ old_f = ::SelectObject(hdc, (is_accent || is_danger) ? font_bold_ : font_ui_);
        RECT tr = rc;
        if (pressed && !disabled) ::OffsetRect(&tr, 1, 1);
        ::DrawTextW(hdc, txt.c_str(), static_cast<int>(txt.size()), &tr,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
        ::SelectObject(hdc, old_f);
    }

    void apply_child_control_themes() {
        const wchar_t* edit_theme  = theme_.dark ? L"DarkMode_Explorer" : L"Explorer";
        const wchar_t* combo_theme = theme_.dark ? L"DarkMode_CFD" : L"CFD";
        for (HWND h : edits_) ::SetWindowTheme(h, edit_theme, nullptr);
        if (edt_log_) ::SetWindowTheme(edt_log_, edit_theme, nullptr);
        if (lst_conv_) ::SetWindowTheme(lst_conv_, edit_theme, nullptr);
        for (HWND h : combos_) ::SetWindowTheme(h, combo_theme, nullptr);
        for (HWND h : card_checks_) ::SetWindowTheme(h, L"", L"");
    }

    void apply_theme(bool dark) {
        theme_.reset(dark);
        if (!hwnd_) return;
        apply_window_dark_titlebar(hwnd_, dark);
        apply_child_control_themes();
        set_ctrl_text(btn_theme_, dark ? L"☀ ライト" : L"☾ ダーク");
        ::SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
                       SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED);
        ::RedrawWindow(hwnd_, nullptr, nullptr,
                       RDW_ERASE | RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_UPDATENOW | RDW_FRAME);
    }

    void switch_tab(int tab) {
        active_tab_ = std::clamp(tab, 0, 3);
        auto set_vis = [](const std::vector<HWND>& ctrls, bool vis) {
            for (HWND h : ctrls) {
                if (h) ::ShowWindow(h, vis ? SW_SHOW : SW_HIDE);
            }
        };
        set_vis(tab_main_ctrls_, active_tab_ == 0);
        set_vis(tab_adv_ctrls_,  active_tab_ == 1);
        set_vis(tab_env_ctrls_,  active_tab_ == 2);
        set_vis(tab_conv_ctrls_, active_tab_ == 3);
        if (active_tab_ == 0) {
            const bool is_m5_vis = is_m5_config_hint(cfg_);
            if (lbl_ds4_speed_) ::ShowWindow(lbl_ds4_speed_, is_m5_vis ? SW_HIDE : SW_SHOW);
            if (cmb_ds4_speed_) ::ShowWindow(cmb_ds4_speed_, is_m5_vis ? SW_HIDE : SW_SHOW);
            if (lbl_m5_profile_) ::ShowWindow(lbl_m5_profile_, is_m5_vis ? SW_SHOW : SW_HIDE);
            if (cmb_m5_profile_) ::ShowWindow(cmb_m5_profile_, is_m5_vis ? SW_SHOW : SW_HIDE);
        }

        RECT rc{};
        ::GetClientRect(hwnd_, &rc);
        layout(rc.right - rc.left, rc.bottom - rc.top);
        ::RedrawWindow(hwnd_, nullptr, nullptr,
                       RDW_ERASE | RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_UPDATENOW);
        if (active_tab_ == 3 && lst_conv_) refresh_conversations();
    }

    void build_controls() {
        HDC hdc = ::GetDC(hwnd_);
        dpi_ = hdc ? ::GetDeviceCaps(hdc, LOGPIXELSX) : 96;
        if (hdc) ::ReleaseDC(hwnd_, hdc);

        font_ui_   = ::CreateFontW(-dp(13), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        font_bold_ = ::CreateFontW(-dp(13), 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Yu Gothic UI");
        font_mono_ = ::CreateFontW(-dp(12), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                                   DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                                   CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");

        // Header (always visible)
        lbl_status_  = make_ctrl(L"STATIC", L"状態: 停止中", SS_LEFT | SS_NOPREFIX, 0, 0, font_bold_);
        lbl_metrics_ = make_ctrl(L"STATIC", L"API: 停止中 | モデル: - | slots: - | VRAM: - | 日本語ガード: OFF | ステアリング: OFF",
                                 SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS, 0, 0, font_ui_);
        btn_theme_   = make_owner_btn(theme_.dark ? L"☀ ライト" : L"☾ ダーク", IDC_BTN_THEME);

        // Top 4-tab bar (always visible, owner-drawn for crisp Dark/Light rendering)
        btn_tab_main_ = make_owner_btn(L"  メイン  ", IDC_TAB_MAIN);
        btn_tab_adv_  = make_owner_btn(L"  詳細設定  ", IDC_TAB_ADV);
        btn_tab_env_  = make_owner_btn(L"  環境・ビルド  ", IDC_TAB_ENV);
        btn_tab_conv_ = make_owner_btn(L"  会話  ", IDC_TAB_CONV);

        // ========= Tab 1: Main =========
        btn_start_     = make_owner_btn(L"▶ サーバー起動", IDC_BTN_START, &tab_main_ctrls_);
        btn_stop_      = make_owner_btn(L"■ 停止", IDC_BTN_STOP, &tab_main_ctrls_);
        btn_copy_url_  = make_owner_btn(L"API URL コピー", IDC_BTN_COPY_URL, &tab_main_ctrls_);
        lbl_lock_hint_ = make_ctrl(L"STATIC", L"", SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS, 0, 0, font_ui_, &tab_main_ctrls_);
        lbl_hw_banner_ = make_ctrl(L"STATIC", L"ハードウェア診断中...",
                                   SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS | WS_BORDER,
                                   IDC_LBL_HW_BANNER, 0, font_bold_, &tab_main_ctrls_);

        lbl_factory_   = make_card_label(L"初期プロファイル:", &tab_main_ctrls_);
        cmb_factory_   = make_combo(CBS_DROPDOWNLIST, IDC_CMB_FACTORY_PROFILE, &tab_main_ctrls_);
        for (FactoryProfileKind fk : {FactoryProfileKind::X, FactoryProfileKind::H, FactoryProfileKind::N,
                                      FactoryProfileKind::M5, FactoryProfileKind::L, FactoryProfileKind::S,
                                      FactoryProfileKind::MG, FactoryProfileKind::Custom}) {
            const std::wstring lbl = utf8_to_wide(factory_profile_label_ja(fk));
            ::SendMessageW(cmb_factory_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
        }
        ::SendMessageW(cmb_factory_, CB_SETCURSEL, 1, 0);
        btn_ds4_guide_ = make_owner_btn(L"X 4ステップ導入ガイド", IDC_BTN_DS4_GUIDE, &tab_main_ctrls_);

        lbl_personal_           = make_card_label(L"個人プロファイル:", &tab_main_ctrls_);
        cmb_personal_           = make_combo(CBS_DROPDOWNLIST, IDC_CMB_PERSONAL_PROFILE, &tab_main_ctrls_);
        btn_personal_new_       = make_owner_btn(L"新規保存...", IDC_BTN_PERSONAL_NEW, &tab_main_ctrls_);
        btn_personal_overwrite_ = make_owner_btn(L"上書き保存", IDC_BTN_PERSONAL_OVERWRITE, &tab_main_ctrls_);
        btn_personal_delete_    = make_owner_btn(L"削除", IDC_BTN_PERSONAL_DELETE, &tab_main_ctrls_);

        lbl_pack_ = make_card_label(L"モデル:", &tab_main_ctrls_);
        cmb_pack_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_PACK, &tab_main_ctrls_);
        lbl_ds4_speed_ = make_card_label(L"X Speed Mode:", &tab_main_ctrls_);
        cmb_ds4_speed_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_DS4_SPEED, &tab_main_ctrls_);
        for (Ds4SpeedMode sm : {Ds4SpeedMode::Lossless, Ds4SpeedMode::SmartHybrid,
                                Ds4SpeedMode::Turbo20Plus, Ds4SpeedMode::MaxSpeed}) {
            const std::wstring lbl = utf8_to_wide(ds4_speed_mode_label_ja(sm));
            ::SendMessageW(cmb_ds4_speed_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
        }
        ::SendMessageW(cmb_ds4_speed_, CB_SETCURSEL, 0, 0);

        lbl_m5_profile_ = make_card_label(L"M5 動作モード:", &tab_main_ctrls_);
        cmb_m5_profile_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_M5_PROFILE, &tab_main_ctrls_);
        for (M5BehaviorProfile mp : {M5BehaviorProfile::Standard, M5BehaviorProfile::Creative,
                                     M5BehaviorProfile::Reasoning}) {
            const std::wstring lbl = utf8_to_wide(m5_behavior_profile_label_ja(mp));
            ::SendMessageW(cmb_m5_profile_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
        }
        ::SendMessageW(cmb_m5_profile_, CB_SETCURSEL, 0, 0);

        lbl_host_ = make_card_label(L"Bind IP:", &tab_main_ctrls_);
        edt_host_ = make_edit(L"127.0.0.1", 0, IDC_EDT_HOST, &tab_main_ctrls_);
        lbl_port_ = make_card_label(L"ポート:", &tab_main_ctrls_);
        edt_port_ = make_edit(L"8080", ES_NUMBER, IDC_EDT_PORT, &tab_main_ctrls_);
        lbl_ctx_  = make_card_label(L"コンテキスト長:", &tab_main_ctrls_);
        cmb_ctx_  = make_combo(CBS_DROPDOWN, IDC_CMB_CTX, &tab_main_ctrls_);
        for (auto* c : {L"32768", L"65536", L"131072", L"262144"}) {
            ::SendMessageW(cmb_ctx_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
        }
        lbl_mem_ = make_card_label(L"メモリ構成:", &tab_main_ctrls_);
        cmb_mem_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_MEM_PROFILE, &tab_main_ctrls_);
        for (auto* c : {L"自動 (RAM 容量で判定・既定)", L"標準 (64 GB)", L"ArcHitecture-L (32 GB)"}) {
            ::SendMessageW(cmb_mem_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
        }
        ::SendMessageW(cmb_mem_, CB_SETCURSEL, 0, 0);
        lbl_mem_diag_ = make_card_label(L"RAM: 確認中...", &tab_main_ctrls_);

        lbl_temp_ = make_card_label(L"既定温度 (Temp):", &tab_main_ctrls_);
        cmb_temp_ = make_combo(CBS_DROPDOWN, IDC_CMB_TEMP, &tab_main_ctrls_);
        for (auto* c : {L"自動 (モデル推奨)", L"0.0", L"0.6", L"0.7", L"1.0"}) {
            ::SendMessageW(cmb_temp_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
        }
        ::SendMessageW(cmb_temp_, CB_SETCURSEL, 0, 0);

        lbl_reasoning_ = make_card_label(L"思考トークン上限:", &tab_main_ctrls_);
        cmb_reasoning_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_REASONING, &tab_main_ctrls_);
        for (auto* c : {L"0: 無制限", L"1024", L"2048", L"4096", L"8192", L"16384", L"思考OFF (enable_thinking=false)"}) {
            ::SendMessageW(cmb_reasoning_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
        }
        ::SendMessageW(cmb_reasoning_, CB_SETCURSEL, 0, 0);

        // Runtime control on Main tab (Language Guard toggle; Control Vector & Ephemeral live in Advanced tab)
        chk_lg_en_    = make_check(L"日本語出力ガード（他言語混入を抑制）", IDC_CHK_LG_EN, &tab_main_ctrls_);
        lbl_lg_badge_ = make_card_label(L"モード: auto", &tab_main_ctrls_);

        // Log viewer
        chk_filter_kw_  = make_check(L"定期チェック(keepwarm)ログを除外", IDC_CHK_FILTER_KW, &tab_main_ctrls_);
        ::SendMessageW(chk_filter_kw_, BM_SETCHECK, BST_CHECKED, 0);
        lbl_kw_count_   = make_card_label(L"除外: 0 行", &tab_main_ctrls_);
        chk_autoscroll_ = make_check(L"自動スクロール", IDC_CHK_AUTOSCROLL, &tab_main_ctrls_);
        ::SendMessageW(chk_autoscroll_, BM_SETCHECK, BST_CHECKED, 0);
        btn_save_log_   = make_owner_btn(L"ログ保存", IDC_BTN_SAVE_LOG, &tab_main_ctrls_);
        btn_clear_log_  = make_owner_btn(L"クリア", IDC_BTN_CLEAR_LOG, &tab_main_ctrls_);
        edt_log_        = make_ctrl(L"EDIT", L"",
                                    ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_HSCROLL | WS_BORDER,
                                    IDC_EDT_LOG, 0, font_mono_, &tab_main_ctrls_);
        ::SendMessageW(edt_log_, EM_SETLIMITTEXT, 4 * 1024 * 1024, 0);

        // ========= Tab 2: Advanced =========
        lbl_models_root_ = make_card_label(L"既定モデル格納フォルダ:", &tab_adv_ctrls_);
        edt_models_root_ = make_edit(L"", ES_READONLY, IDC_EDT_MODELS_ROOT, &tab_adv_ctrls_);
        btn_models_dir_  = make_owner_btn(L"フォルダ変更...", IDC_BTN_MODELS_DIR, &tab_adv_ctrls_);
        btn_browse_pack_ = make_owner_btn(L"単発パック参照...", IDC_BTN_BROWSE_PACK, &tab_adv_ctrls_);

        lbl_profile_   = make_card_label(L"設定プロファイル:", &tab_adv_ctrls_);
        cmb_profile_   = make_combo(CBS_DROPDOWNLIST, IDC_CMB_PROFILE, &tab_adv_ctrls_);
        btn_open_cfg_  = make_owner_btn(L"JSONを開く...", IDC_BTN_OPEN_CFG, &tab_adv_ctrls_);
        btn_save_user_ = make_owner_btn(L"ユーザー設定を保存", IDC_BTN_SAVE_USER, &tab_adv_ctrls_);
        btn_save_as_   = make_owner_btn(L"別名で保存...", IDC_BTN_SAVE_AS, &tab_adv_ctrls_);
        lbl_save_note_ = make_card_label(L"※ ユーザー設定は config\\architec-user.json へ安全保存されます（本番用 prod-architec-*.json は上書き保護）。",
                                         &tab_adv_ctrls_);

        lbl_lg_mode_ = make_card_label(L"日本語出力ガード動作モード:", &tab_adv_ctrls_);
        cmb_lg_mode_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_LG_MODE, &tab_adv_ctrls_);
        ::SendMessageW(cmb_lg_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"auto（日本語時のみ自動抑制・推奨）"));
        ::SendMessageW(cmb_lg_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"ja（常時抑制）"));
        ::SendMessageW(cmb_lg_mode_, CB_SETCURSEL, 0, 0);
        lbl_lg_desc_ = make_card_label(L"非JIS漢字・ハングル・中国語機能語の混入を抑制します。auto 時は中国語/韓国語入力・コードブロックを自動保護します。",
                                       &tab_adv_ctrls_);

        chk_cv_en_         = make_check(L"Control Vector ステアリングを有効にする", IDC_CHK_CV_EN, &tab_adv_ctrls_);
        lbl_cv_model_info_ = make_card_label(L"選択中モデル判定: -", &tab_adv_ctrls_, font_bold_);
        chk_cv_preset_     = make_check(L"検証済みモデルのシンプル設定（規定値）を使用（GGUF指定不要）", IDC_CHK_CV_PRESET, &tab_adv_ctrls_);
        lbl_cv_path_       = make_card_label(L"カスタム GGUF:", &tab_adv_ctrls_);
        edt_cv_path_       = make_edit(L"", 0, IDC_EDT_CV_PATH, &tab_adv_ctrls_);
        btn_cv_browse_     = make_owner_btn(L"参照...", IDC_BTN_BROWSE_CV, &tab_adv_ctrls_);
        lbl_cv_scale_      = make_card_label(L"適用強度 (scale):", &tab_adv_ctrls_);
        edt_cv_scale_      = make_edit(L"1.0", 0, IDC_EDT_CV_SCALE, &tab_adv_ctrls_);
        lbl_cv_mode_       = make_card_label(L"適用方式:", &tab_adv_ctrls_);
        cmb_cv_mode_       = make_combo(CBS_DROPDOWNLIST, IDC_CMB_CV_MODE, &tab_adv_ctrls_);
        ::SendMessageW(cmb_cv_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"project（直交射影・推奨）"));
        ::SendMessageW(cmb_cv_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"add（加算）"));
        lbl_cv_dir_        = make_card_label(L"層方向:", &tab_adv_ctrls_);
        cmb_cv_dir_        = make_combo(CBS_DROPDOWNLIST, IDC_CMB_CV_DIR, &tab_adv_ctrls_);
        ::SendMessageW(cmb_cv_dir_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"per-layer（層別・推奨）"));
        ::SendMessageW(cmb_cv_dir_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"shared（全層共通）"));
        lbl_cv_calib_        = make_card_label(L"自己校正:", &tab_adv_ctrls_);
        cmb_cv_calib_preset_ = make_combo(CBS_DROPDOWNLIST, IDC_CMB_CV_CALIB_PRESET, &tab_adv_ctrls_);
        ::SendMessageW(cmb_cv_calib_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"標準（過剰拒否抑制）"));
        ::SendMessageW(cmb_cv_calib_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"日本語自然度"));
        ::SendMessageW(cmb_cv_calib_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"複合"));
        ::SendMessageW(cmb_cv_calib_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"カスタム (.jsonl)..."));
        ::SendMessageW(cmb_cv_calib_preset_, CB_SETCURSEL, 0, 0);
        btn_cv_calib_        = make_owner_btn(L"⚙ 現在のモデルから自動生成", IDC_BTN_CV_CALIB, &tab_adv_ctrls_);
        prg_cv_calib_        = make_ctrl(PROGRESS_CLASSW, L"", PBS_SMOOTH, IDC_PRG_CV_CALIB, 0, font_ui_, &tab_adv_ctrls_);
        ::SendMessageW(prg_cv_calib_, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
        lbl_cv_calib_status_ = make_ctrl(L"STATIC",
                                         L"オフライン自己校正（外部モデル不要・既存教師 GGUF は無断上書きしません）",
                                         SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS,
                                         IDC_LBL_CV_CALIB_STATUS, 0, font_ui_, &tab_adv_ctrls_);
        card_statics_.push_back(lbl_cv_calib_status_);

        chk_loop_en_       = make_check(L"Adaptive Loop (Qwen4)", IDC_CHK_LOOP_EN, &tab_adv_ctrls_);
        cmb_loop_mode_     = make_combo(CBS_DROPDOWNLIST, IDC_CMB_LOOP_MODE, &tab_adv_ctrls_);
        ::SendMessageW(cmb_loop_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"auto"));
        ::SendMessageW(cmb_loop_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"fixed (T=3)"));
        ::SendMessageW(cmb_loop_mode_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(L"fixed (T=2)"));
        ::SendMessageW(cmb_loop_mode_, CB_SETCURSEL, 0, 0);
        edt_loop_adapter_  = make_edit(L"", 0, IDC_EDT_LOOP_ADAPTER, &tab_adv_ctrls_);
        btn_loop_browse_   = make_owner_btn(L"参照...", IDC_BTN_BROWSE_LOOP, &tab_adv_ctrls_);
        chk_ephemeral_     = make_check(L"機密エフェメラル（SSD痕跡0B・終了時ゼロクリア）", IDC_CHK_EPHEMERAL, &tab_adv_ctrls_);

        // ========= Tab 3: Environment & Build =========
        lbl_env_summary_ = make_card_label(L"環境診断: 確認中...", &tab_env_ctrls_, font_bold_);
        edt_env_detail_  = make_edit(L"", ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL,
                                     IDC_EDT_ENV_DETAIL, &tab_env_ctrls_, font_mono_);
        btn_rescan_      = make_owner_btn(L"↻ 環境再スキャン", IDC_BTN_RESCAN, &tab_env_ctrls_);
        btn_admin_       = make_owner_btn(is_process_elevated() ? L"管理者権限で実行中" : L"🛡 管理者で再起動",
                                          IDC_BTN_ADMIN, &tab_env_ctrls_);
        if (is_process_elevated()) ::EnableWindow(btn_admin_, FALSE);

        lbl_toolchain_  = make_card_label(L"ツールチェーン: 確認中...", &tab_env_ctrls_);
        lbl_preset_     = make_card_label(L"ビルドプリセット:", &tab_env_ctrls_);
        cmb_preset_     = make_combo(CBS_DROPDOWNLIST, IDC_CMB_PRESET, &tab_env_ctrls_);
        for (BuildPreset bp : kBuildPresetOrder) {
            const std::wstring lbl = build_preset_label(bp);
            ::SendMessageW(cmb_preset_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
        }
        ::SendMessageW(cmb_preset_, CB_SETCURSEL, 0, 0);
        chk_auto_start_ = make_check(L"ビルド完了後に自動でサーバーを起動", IDC_CHK_AUTO_START, &tab_env_ctrls_);
        ::SendMessageW(chk_auto_start_, BM_SETCHECK, BST_CHECKED, 0);
        btn_build_      = make_owner_btn(L"⚙ オフラインビルド実行", IDC_BTN_BUILD, &tab_env_ctrls_);
        prg_build_      = make_ctrl(PROGRESS_CLASSW, L"", PBS_SMOOTH, IDC_PRG_BUILD, 0, font_ui_, &tab_env_ctrls_);
        ::SendMessageW(prg_build_, PBM_SETRANGE, 0, MAKELPARAM(0, 100));

        // Model onboarding (tools/prepare_model.py)
        lbl_onboard_      = make_card_label(L"導入モデル:", &tab_env_ctrls_);
        cmb_onboard_      = make_combo(CBS_DROPDOWNLIST, IDC_CMB_ONBOARD_MODEL, &tab_env_ctrls_);
        for (const auto& sp : get_model_onboarding_catalog()) {
            const std::wstring lbl = utf8_to_wide(sp.label);
            ::SendMessageW(cmb_onboard_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(lbl.c_str()));
        }
        ::SendMessageW(cmb_onboard_, CB_SETCURSEL, 0, 0);
        btn_model_setup_  = make_owner_btn(L"⬇ モデル導入開始", IDC_BTN_MODEL_SETUP, &tab_env_ctrls_);
        btn_model_cancel_ = make_owner_btn(L"導入を中断", IDC_BTN_MODEL_CANCEL, &tab_env_ctrls_);
        lbl_model_status_ = make_ctrl(L"STATIC", L"導入状況: 待機中", SS_LEFT | SS_NOPREFIX | SS_ENDELLIPSIS,
                                      IDC_LBL_MODEL_STATUS, 0, font_ui_, &tab_env_ctrls_);
        card_statics_.push_back(lbl_model_status_);
        ::EnableWindow(btn_model_cancel_, FALSE);

        // ========= Tab 4: Conversations =========
        lbl_conv_summary_ = make_card_label(L"会話: 未取得（[更新] で /v1/conversations を取得）", &tab_conv_ctrls_, font_bold_);
        btn_conv_refresh_ = make_owner_btn(L"↻ 更新", IDC_BTN_CONV_REFRESH, &tab_conv_ctrls_);
        btn_conv_delete_  = make_owner_btn(L"選択した会話を削除", IDC_BTN_CONV_DELETE, &tab_conv_ctrls_);
        lst_conv_ = make_ctrl(L"LISTBOX", L"",
                              LBS_NOTIFY | LBS_NOINTEGRALHEIGHT | WS_VSCROLL | WS_HSCROLL | WS_BORDER | WS_TABSTOP,
                              IDC_LST_CONV, 0, font_mono_, &tab_conv_ctrls_);

        apply_child_control_themes();
        switch_tab(0);
    }

    void move(HWND h, int x, int y, int w, int ht) {
        if (h) ::MoveWindow(h, x, y, std::max(1, w), std::max(1, ht), TRUE);
    }

    void layout(int W, int H) {
        if (W < 200 || H < 200) return;
        const int pad = dp(12);
        const int row_h = dp(26);
        const int gap = dp(8);
        const int card_hdr = dp(26);
        int y = pad;

        sections_.clear();

        // Header bar
        move(lbl_status_, pad, y + dp(3), W - pad * 2 - dp(104), dp(22));
        move(btn_theme_, W - pad - dp(96), y, dp(96), dp(28));
        y += dp(26);
        move(lbl_metrics_, pad, y, W - pad * 2, dp(20));
        y += dp(24);

        // 4-tab bar
        const int tab_w = dp(136);
        const int tab_h = dp(30);
        move(btn_tab_main_, pad, y, tab_w, tab_h);
        move(btn_tab_adv_,  pad + tab_w + dp(4), y, tab_w, tab_h);
        move(btn_tab_env_,  pad + (tab_w + dp(4)) * 2, y, tab_w + dp(14), tab_h);
        move(btn_tab_conv_, pad + (tab_w + dp(4)) * 3 + dp(14), y, tab_w - dp(36), tab_h);
        y += tab_h + dp(10);

        const int cw = W - pad * 2;
        const int ix = pad + dp(12);
        const int iw = cw - dp(24);

        if (active_tab_ == 0) {
            // === Tab 1: Main ===
            move(btn_start_, pad, y, dp(164), dp(32));
            move(btn_stop_,  pad + dp(174), y, dp(104), dp(32));
            move(btn_copy_url_, pad + dp(286), y, dp(132), dp(32));
            move(lbl_lock_hint_, pad + dp(428), y + dp(6), cw - dp(428), dp(22));
            y += dp(38);

            // Hardware diagnosis / overspec warning banner
            move(lbl_hw_banner_, pad, y, cw, dp(24));
            y += dp(30);

            // Card 1: 2-tier Profile & Basic settings
            const int row_m = dp(24);
            const int gap_m = dp(6);
            const int hdr_m = dp(22);
            const int c1_h = hdr_m + row_m * 6 + gap_m * 5 + dp(10);
            sections_.push_back({{pad, y, pad + cw, y + c1_h}, L"プロファイル・基本設定（初期5種は保護・個人設定は config\\profiles\\ へ保存）"});
            int cy = y + hdr_m + dp(3);

            // Row 1: Factory profile (5 presets) + X 4-step guide button
            move(lbl_factory_, ix, cy + dp(2), dp(112), row_m);
            move(cmb_factory_, ix + dp(116), cy, std::max(dp(260), iw - dp(116) - dp(168)), dp(220));
            move(btn_ds4_guide_, ix + iw - dp(160), cy, dp(160), row_m);

            // Row 2: Personal profile + New / Overwrite / Delete
            cy += row_m + gap_m;
            move(lbl_personal_, ix, cy + dp(2), dp(112), row_m);
            move(cmb_personal_, ix + dp(116), cy, std::max(dp(180), iw - dp(116) - dp(264)), dp(200));
            move(btn_personal_new_,       ix + iw - dp(256), cy, dp(88), row_m);
            move(btn_personal_overwrite_, ix + iw - dp(162), cy, dp(90), row_m);
            move(btn_personal_delete_,    ix + iw - dp(66),  cy, dp(66), row_m);

            // Row 3: Model pack + X Speed Mode
            cy += row_m + gap_m;
            const int speed_w = dp(236);
            const int speed_lbl_w = dp(92);
            move(lbl_pack_, ix, cy + dp(2), dp(60), row_m);
            move(cmb_pack_, ix + dp(64), cy, std::max(dp(200), iw - dp(64) - speed_lbl_w - speed_w - dp(14)), dp(220));
            move(lbl_ds4_speed_, ix + iw - speed_lbl_w - speed_w - dp(4), cy + dp(2), speed_lbl_w, row_m);
            move(cmb_ds4_speed_, ix + iw - speed_w, cy, speed_w, dp(180));
            move(lbl_m5_profile_, ix + iw - speed_lbl_w - speed_w - dp(4), cy + dp(2), speed_lbl_w, row_m);
            move(cmb_m5_profile_, ix + iw - speed_w, cy, speed_w, dp(180));

            // Row 4: Bind IP / Port / Context
            cy += row_m + gap_m;
            int x = ix;
            move(lbl_host_, x, cy + dp(2), dp(56), row_m); x += dp(60);
            move(edt_host_, x, cy, dp(124), row_m); x += dp(134);
            move(lbl_port_, x, cy + dp(2), dp(50), row_m); x += dp(54);
            move(edt_port_, x, cy, dp(76), row_m); x += dp(88);
            move(lbl_ctx_,  x, cy + dp(2), dp(104), row_m); x += dp(108);
            move(cmb_ctx_,  x, cy, std::max(dp(120), ix + iw - x), dp(160));

            // Row 5: Memory profile + RAM diagnosis
            cy += row_m + gap_m;
            move(lbl_mem_, ix, cy + dp(2), dp(80), row_m);
            move(cmb_mem_, ix + dp(84), cy, dp(224), dp(160));
            move(lbl_mem_diag_, ix + dp(316), cy + dp(2), std::max(dp(100), iw - dp(316)), row_m);

            // Row 6: Default Temperature + Reasoning Budget
            cy += row_m + gap_m;
            x = ix;
            move(lbl_temp_, x, cy + dp(2), dp(112), row_m); x += dp(116);
            move(cmb_temp_, x, cy, dp(146), dp(160)); x += dp(158);
            move(lbl_reasoning_, x, cy + dp(2), dp(118), row_m); x += dp(122);
            move(cmb_reasoning_, x, cy, std::max(dp(180), ix + iw - x), dp(180));
            y += c1_h + dp(8);

            // Card 2: Runtime toggle (Language Guard only; Control Vector & Ephemeral live in Advanced tab)
            const int c2_h = hdr_m + row_m + dp(10);
            sections_.push_back({{pad, y, pad + cw, y + c2_h}, L"ランタイム制御（既定 OFF・詳細設定タブで調整可能）"});
            cy = y + hdr_m + dp(3);
            move(chk_lg_en_, ix, cy, dp(286), row_m);
            move(lbl_lg_badge_, ix + dp(292), cy + dp(2), std::max(dp(140), iw - dp(292)), row_m);
            y += c2_h + dp(8);

            // Card 3: Real-time Log Viewer (fills remaining height)
            const int log_card_h = std::max(dp(140), H - y - pad);
            sections_.push_back({{pad, y, pad + cw, y + log_card_h}, L"リアルタイムログ"});
            cy = y + hdr_m + dp(2);
            move(chk_filter_kw_, ix, cy, dp(256), row_m);
            move(lbl_kw_count_, ix + dp(264), cy + dp(2), dp(100), row_m);
            move(chk_autoscroll_, ix + dp(370), cy, dp(130), row_m);
            move(btn_save_log_, ix + iw - dp(168), cy, dp(82), row_m);
            move(btn_clear_log_, ix + iw - dp(80), cy, dp(80), row_m);
            cy += row_m + dp(5);
            move(edt_log_, ix, cy, iw, std::max(dp(80), y + log_card_h - cy - dp(8)));
        } else if (active_tab_ == 1) {
            // === Tab 2: Advanced ===
            // Compact vertical rhythm (row_h2 / card_hdr2 / gap2 / cgap) keeps all 4 cards inside dp(640) min height.
            const int row_h2 = dp(24);
            const int card_hdr2 = dp(22);
            const int gap2 = dp(4);
            const int cgap = dp(5);
            const int c1_h = card_hdr2 + row_h2 * 3 + gap2 * 2 + dp(6);
            sections_.push_back({{pad, y, pad + cw, y + c1_h}, L"モデル格納フォルダ・設定プロファイル管理"});
            int cy = y + card_hdr2 + dp(2);
            move(lbl_models_root_, ix, cy + dp(2), dp(164), row_h2);
            move(edt_models_root_, ix + dp(168), cy, iw - dp(416), row_h2);
            move(btn_models_dir_,  ix + iw - dp(242), cy, dp(116), row_h2);
            move(btn_browse_pack_, ix + iw - dp(120), cy, dp(120), row_h2);

            cy += row_h2 + gap2;
            move(lbl_profile_,   ix, cy + dp(2), dp(124), row_h2);
            move(cmb_profile_,   ix + dp(128), cy, iw - dp(476), dp(200));
            move(btn_open_cfg_,  ix + iw - dp(342), cy, dp(104), row_h2);
            move(btn_save_user_, ix + iw - dp(232), cy, dp(130), row_h2);
            move(btn_save_as_,   ix + iw - dp(96),  cy, dp(96),  row_h2);

            cy += row_h2 + gap2;
            move(lbl_save_note_, ix, cy + dp(2), iw, row_h2);
            y += c1_h + cgap;

            // Card 2: Language Guard details
            const int c2_h = card_hdr2 + row_h2 * 2 + gap2 + dp(6);
            sections_.push_back({{pad, y, pad + cw, y + c2_h}, L"日本語出力ガード詳細"});
            cy = y + card_hdr2 + dp(2);
            move(lbl_lg_mode_, ix, cy + dp(2), dp(188), row_h2);
            move(cmb_lg_mode_, ix + dp(192), cy, dp(310), dp(140));
            cy += row_h2 + gap2;
            move(lbl_lg_desc_, ix, cy + dp(2), iw, row_h2);
            y += c2_h + cgap;

            // Card 3: Control Vector ON/OFF, details & one-click self-calibration panel
            const int c3_h = card_hdr2 + row_h2 * 6 + gap2 * 5 + dp(6);
            sections_.push_back({{pad, y, pad + cw, y + c3_h}, L"Control Vector ステアリング（既定 OFF）"});
            cy = y + card_hdr2 + dp(2);
            move(chk_cv_en_, ix, cy, dp(288), row_h2);
            move(lbl_cv_model_info_, ix + dp(296), cy + dp(2), iw - dp(296), row_h2);
            cy += row_h2 + gap2;
            move(chk_cv_preset_, ix, cy, iw, row_h2);
            cy += row_h2 + gap2;
            move(lbl_cv_path_, ix, cy + dp(2), dp(110), row_h2);
            move(edt_cv_path_, ix + dp(114), cy, iw - dp(194), row_h2);
            move(btn_cv_browse_, ix + iw - dp(74), cy, dp(74), row_h2);
            cy += row_h2 + gap2;
            int x = ix;
            move(lbl_cv_scale_, x, cy + dp(2), dp(112), row_h2); x += dp(116);
            move(edt_cv_scale_, x, cy, dp(76), row_h2); x += dp(88);
            move(lbl_cv_mode_,  x, cy + dp(2), dp(68), row_h2); x += dp(72);
            move(cmb_cv_mode_,  x, cy, dp(184), dp(140)); x += dp(196);
            move(lbl_cv_dir_,   x, cy + dp(2), dp(54), row_h2); x += dp(58);
            move(cmb_cv_dir_,   x, cy, std::max(dp(140), ix + iw - x), dp(140));
            cy += row_h2 + gap2;
            move(lbl_cv_calib_, ix, cy + dp(2), dp(72), row_h2);
            move(cmb_cv_calib_preset_, ix + dp(76), cy, std::max(dp(200), iw - dp(76) - dp(248)), dp(180));
            move(btn_cv_calib_, ix + iw - dp(240), cy, dp(240), row_h2);
            cy += row_h2 + gap2;
            const int prg_w = std::min(dp(240), iw / 3);
            move(prg_cv_calib_, ix, cy + dp(3), prg_w, dp(16));
            move(lbl_cv_calib_status_, ix + prg_w + dp(10), cy + dp(2), std::max(dp(160), iw - prg_w - dp(10)), row_h2);
            y += c3_h + cgap;

            // Card 4: Adaptive Looped (Qwen4) & Confidential Ephemeral mode - 2 compact rows
            const int c4_h = card_hdr2 + row_h2 * 2 + gap2 + dp(6);
            sections_.push_back({{pad, y, pad + cw, y + c4_h}, L"実行オプション（Adaptive Looped / 機密エフェメラル・既定 OFF）"});
            cy = y + card_hdr2 + dp(2);
            move(chk_loop_en_, ix, cy, dp(196), row_h2);
            move(cmb_loop_mode_, ix + dp(204), cy, dp(132), dp(140));
            move(edt_loop_adapter_, ix + dp(344), cy, iw - dp(344) - dp(80), row_h2);
            move(btn_loop_browse_, ix + iw - dp(74), cy, dp(74), row_h2);
            cy += row_h2 + gap2;
            move(chk_ephemeral_, ix, cy, iw, row_h2);
        } else if (active_tab_ == 3) {
            // === Tab 4: Conversations ===
            const int c_h = std::max(dp(260), H - y - pad);
            sections_.push_back({{pad, y, pad + cw, y + c_h}, L"保存済み会話セッション（/v1/conversations）"});
            int cy = y + card_hdr + dp(4);
            move(lbl_conv_summary_, ix, cy + dp(2), iw - dp(332), dp(22));
            move(btn_conv_refresh_, ix + iw - dp(324), cy, dp(100), row_h);
            move(btn_conv_delete_,  ix + iw - dp(216), cy, dp(216), row_h);
            cy += row_h + dp(8);
            move(lst_conv_, ix, cy, iw, std::max(dp(120), y + c_h - cy - dp(10)));
        } else {
            // === Tab 3: Environment & Build ===
            const int c2_h = card_hdr + row_h * 3 + gap * 2 + dp(18);
            const int c3_h = card_hdr + row_h * 2 + gap + dp(18);
            const int c1_h = std::max(dp(200), H - y - c2_h - c3_h - pad * 3);
            sections_.push_back({{pad, y, pad + cw, y + c1_h}, L"環境診断・解決パス一覧"});
            int cy = y + card_hdr + dp(4);
            move(lbl_env_summary_, ix, cy + dp(2), iw - dp(296), dp(22));
            move(btn_rescan_, ix + iw - dp(288), cy, dp(136), row_h);
            move(btn_admin_,  ix + iw - dp(146), cy, dp(146), row_h);
            cy += row_h + dp(8);
            move(edt_env_detail_, ix, cy, iw, std::max(dp(120), y + c1_h - cy - dp(10)));
            y += c1_h + dp(10);

            sections_.push_back({{pad, y, pad + cw, y + c3_h}, L"モデル選択導入 (tools/prepare_model.py)"});
            cy = y + card_hdr + dp(4);
            move(lbl_onboard_, ix, cy + dp(3), dp(88), row_h);
            move(cmb_onboard_, ix + dp(92), cy, std::max(dp(200), iw - dp(92) - dp(304)), dp(200));
            move(btn_model_setup_,  ix + iw - dp(296), cy, dp(152), dp(28));
            move(btn_model_cancel_, ix + iw - dp(136), cy, dp(136), dp(28));
            cy += row_h + gap;
            move(lbl_model_status_, ix, cy + dp(2), iw, row_h);
            y += c3_h + dp(10);

            sections_.push_back({{pad, y, pad + cw, y + c2_h}, L"ツールチェーン診断・オフラインビルド"});
            cy = y + card_hdr + dp(4);
            move(lbl_toolchain_, ix, cy + dp(2), iw, row_h);
            cy += row_h + gap;
            move(lbl_preset_, ix, cy + dp(3), dp(122), row_h);
            move(cmb_preset_, ix + dp(126), cy, dp(260), dp(160));
            move(chk_auto_start_, ix + dp(398), cy, dp(250), row_h);
            move(btn_build_, ix + iw - dp(184), cy, dp(184), dp(28));
            cy += row_h + gap;
            move(prg_build_, ix, cy + dp(3), iw, dp(18));
        }
    }

    static int factory_kind_to_combo_idx(FactoryProfileKind k) {
        switch (k) {
            case FactoryProfileKind::X: return 0;
            case FactoryProfileKind::H: return 1;
            case FactoryProfileKind::N: return 2;
            case FactoryProfileKind::M5: return 3;
            case FactoryProfileKind::L: return 4;
            case FactoryProfileKind::S: return 5;
            case FactoryProfileKind::MG: return 6;
            default: return 7;
        }
    }

    static FactoryProfileKind combo_idx_to_factory_kind(int idx) {
        switch (idx) {
            case 0: return FactoryProfileKind::X;
            case 1: return FactoryProfileKind::H;
            case 2: return FactoryProfileKind::N;
            case 3: return FactoryProfileKind::M5;
            case 4: return FactoryProfileKind::L;
            case 5: return FactoryProfileKind::S;
            case 6: return FactoryProfileKind::MG;
            default: return FactoryProfileKind::Custom;
        }
    }

    static int m5_profile_to_combo_idx(M5BehaviorProfile p) {
        switch (p) {
            case M5BehaviorProfile::Creative: return 1;
            case M5BehaviorProfile::Reasoning: return 2;
            default: return 0;
        }
    }

    static M5BehaviorProfile combo_idx_to_m5_profile(int idx) {
        if (idx == 1) return M5BehaviorProfile::Creative;
        if (idx == 2) return M5BehaviorProfile::Reasoning;
        return M5BehaviorProfile::Standard;
    }

    static int ds4_speed_to_combo_idx(Ds4SpeedMode m) {
        switch (m) {
            case Ds4SpeedMode::SmartHybrid: return 1;
            case Ds4SpeedMode::Turbo20Plus: return 2;
            case Ds4SpeedMode::MaxSpeed: return 3;
            default: return 0;
        }
    }

    static Ds4SpeedMode combo_idx_to_ds4_speed(int idx) {
        switch (idx) {
            case 1: return Ds4SpeedMode::SmartHybrid;
            case 2: return Ds4SpeedMode::Turbo20Plus;
            case 3: return Ds4SpeedMode::MaxSpeed;
            default: return Ds4SpeedMode::Lossless;
        }
    }

    static int reasoning_to_combo_idx(int budget, bool thinking_off) {
        if (thinking_off) return 6;
        switch (budget) {
            case 1024: return 1;
            case 2048: return 2;
            case 4096: return 3;
            case 8192: return 4;
            case 16384: return 5;
            default: return 0;
        }
    }

    static void combo_idx_to_reasoning(int idx, int& budget_out, bool& thinking_off_out) {
        thinking_off_out = (idx == 6);
        static constexpr int kBudgets[] = {0, 1024, 2048, 4096, 8192, 16384, 0};
        budget_out = (idx >= 0 && idx <= 6) ? kBudgets[idx] : 0;
    }

    static int m5_effort_to_combo_idx(const std::string& eff) {
        const std::string low = to_lower_ascii(eff);
        if (low == "none") return 1;
        if (low == "low") return 2;
        if (low == "high") return 3;
        if (low == "max") return 4;
        return 0;  // auto
    }

    static std::string combo_idx_to_m5_effort(int idx) {
        switch (idx) {
            case 1: return "none";
            case 2: return "low";
            case 3: return "high";
            case 4: return "max";
            default: return "";
        }
    }

    void repopulate_reasoning_combo(bool is_m5) {
        if (!cmb_reasoning_ || reasoning_combo_is_m5_ == is_m5) return;
        reasoning_combo_is_m5_ = is_m5;
        ::SendMessageW(cmb_reasoning_, CB_RESETCONTENT, 0, 0);
        if (is_m5) {
            set_ctrl_text(lbl_reasoning_, L"推論強度 (Effort):");
            for (auto* c : {L"auto (既定 high)", L"none (即答 0.26s・思考スキップ)",
                            L"low (軽量思考)", L"high (標準思考)", L"max (最大思考)"}) {
                ::SendMessageW(cmb_reasoning_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
            }
            ::SendMessageW(cmb_reasoning_, CB_SETCURSEL, m5_effort_to_combo_idx(cfg_.default_reasoning_effort), 0);
        } else {
            set_ctrl_text(lbl_reasoning_, L"思考トークン上限:");
            for (auto* c : {L"0: 無制限", L"1024", L"2048", L"4096", L"8192", L"16384", L"思考OFF (enable_thinking=false)"}) {
                ::SendMessageW(cmb_reasoning_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(c));
            }
            ::SendMessageW(cmb_reasoning_, CB_SETCURSEL,
                           reasoning_to_combo_idx(cfg_.reasoning_budget_tokens, cfg_.default_enable_thinking_off), 0);
        }
    }

    void repopulate_personal_profile_combo(const fs::path& active_path) {
        personal_profiles_ = discover_personal_profiles(root_dir_);
        if (!cmb_personal_) return;
        ::SendMessageW(cmb_personal_, CB_RESETCONTENT, 0, 0);
        ::SendMessageW(cmb_personal_, CB_ADDSTRING, 0,
                       reinterpret_cast<LPARAM>(L"（未選択 — 初期プロファイル / 既存設定）"));
        int sel = 0;
        for (size_t i = 0; i < personal_profiles_.size(); ++i) {
            std::wstring label = personal_profiles_[i].stem().wstring();
            ::SendMessageW(cmb_personal_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
            if (!active_path.empty() &&
                _wcsicmp(personal_profiles_[i].lexically_normal().wstring().c_str(),
                         active_path.lexically_normal().wstring().c_str()) == 0) {
                sel = static_cast<int>(i) + 1;
            }
        }
        ::SendMessageW(cmb_personal_, CB_SETCURSEL, sel, 0);
    }

    fs::path selected_personal_profile_path() const {
        if (!cmb_personal_) return {};
        const int sel = static_cast<int>(::SendMessageW(cmb_personal_, CB_GETCURSEL, 0, 0));
        if (sel >= 1 && static_cast<size_t>(sel - 1) < personal_profiles_.size()) {
            return personal_profiles_[static_cast<size_t>(sel - 1)];
        }
        return {};
    }

    void update_hardware_diagnosis(bool write_json = true) {
        hw_snap_ = collect_hardware_snapshot(&cfg_, root_dir_);
        const FactoryProfileKind fk = infer_factory_profile_from_config(cfg_, root_dir_);
        hw_diag_ = evaluate_hardware_diagnosis(hw_snap_, cfg_, fk);
        if (lbl_hw_banner_) {
            set_ctrl_text(lbl_hw_banner_, L" " + utf8_to_wide(hw_diag_.banner_ja));
            ::InvalidateRect(lbl_hw_banner_, nullptr, TRUE);
        }
        if (write_json && !cfg_.ephemeral) {
            write_hardware_diagnosis_json(root_dir_ / L"logs" / L"hardware-diagnosis.json", hw_diag_);
        }
    }

    void repopulate_profile_combo(const fs::path& active_path) {
        profiles_ = discover_config_profiles(root_dir_);
        if (!active_path.empty()) {
            bool found = false;
            for (const auto& p : profiles_) {
                if (_wcsicmp(p.lexically_normal().wstring().c_str(),
                             active_path.lexically_normal().wstring().c_str()) == 0) {
                    found = true;
                    break;
                }
            }
            if (!found) profiles_.insert(profiles_.begin(), active_path.lexically_normal());
        }
        ::SendMessageW(cmb_profile_, CB_RESETCONTENT, 0, 0);
        int sel = 0;
        for (size_t i = 0; i < profiles_.size(); ++i) {
            std::wstring label = profiles_[i].filename().wstring();
            if (is_protected_prod_profile(profiles_[i])) label += L" (保護)";
            ::SendMessageW(cmb_profile_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(label.c_str()));
            if (!active_path.empty() &&
                _wcsicmp(profiles_[i].lexically_normal().wstring().c_str(),
                         active_path.lexically_normal().wstring().c_str()) == 0) {
                sel = static_cast<int>(i);
            }
        }
        if (!profiles_.empty()) {
            ::SendMessageW(cmb_profile_, CB_SETCURSEL, sel, 0);
        }
    }

    void repopulate_pack_combo() {
        const fs::path mroot = resolve_models_root(prefs_, root_dir_);
        packs_ = discover_model_packs(cfg_, root_dir_, mroot, false, M5DefaultAssetPaths{}, true);
        fs::path cur_pack;
        bool cur_is_abl = false;
        if (!cfg_.pack_dir.empty()) {
            cur_pack = fs::path(utf8_to_wide(cfg_.pack_dir));
            if (!cur_pack.is_absolute()) {
                fs::path base = cfg_.cwd.empty() ? root_dir_ : fs::path(utf8_to_wide(cfg_.cwd));
                if (!base.is_absolute()) base = root_dir_ / base;
                cur_pack = (base / cur_pack).lexically_normal();
            } else {
                cur_pack = cur_pack.lexically_normal();
            }
            cur_is_abl = is_abliterated_pack_dir(cur_pack);
            if (!cur_is_abl) {
                bool found = false;
                for (const auto& p : packs_) {
                    if (_wcsicmp(p.wstring().c_str(), cur_pack.wstring().c_str()) == 0) {
                        found = true;
                        break;
                    }
                }
                if (!found && !cur_pack.empty()) packs_.insert(packs_.begin(), cur_pack);
            }
        }

        const std::vector<std::string> labels = build_pack_combo_labels(packs_);
        ::SendMessageW(cmb_pack_, CB_RESETCONTENT, 0, 0);
        int sel = cur_is_abl ? -1 : 0;
        for (size_t i = 0; i < packs_.size(); ++i) {
            const std::wstring wlabel = utf8_to_wide(labels[i]);
            ::SendMessageW(cmb_pack_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(wlabel.c_str()));
            if (!cur_is_abl && !cur_pack.empty() &&
                _wcsicmp(packs_[i].wstring().c_str(), cur_pack.wstring().c_str()) == 0) {
                sel = static_cast<int>(i);
            }
        }
#ifndef CB_SETCUEBANNER
#define CB_SETCUEBANNER 0x1703
#endif
        if (cur_is_abl) {
            ::SendMessageW(cmb_pack_, CB_SETCURSEL, static_cast<WPARAM>(-1), 0);
            ::SendMessageW(cmb_pack_, CB_SETCUEBANNER, 0,
                           reinterpret_cast<LPARAM>(L"旧設定(abl)を参照中 — 通常版モデルを選択してください"));
            if (!warned_abl_pack_) {
                warned_abl_pack_ = true;
                append_log_ui(L"[launcher] 注意: 現在の設定は旧 abl パックを参照しています。通常版モデル＋Control Vector の利用を推奨します。");
            }
        } else {
            ::SendMessageW(cmb_pack_, CB_SETCUEBANNER, 0, reinterpret_cast<LPARAM>(L""));
            if (!packs_.empty()) {
                ::SendMessageW(cmb_pack_, CB_SETCURSEL, sel, 0);
            }
        }
    }

    void sync_ui_from_config() {
        set_ctrl_text(edt_models_root_, resolve_models_root(prefs_, root_dir_).wstring());
        repopulate_pack_combo();
        const FactoryProfileKind inferred_fk = infer_factory_profile_from_config(cfg_, root_dir_);
        if (cmb_factory_) {
            ::SendMessageW(cmb_factory_, CB_SETCURSEL, factory_kind_to_combo_idx(inferred_fk), 0);
        }
        if (cmb_ds4_speed_) {
            ::SendMessageW(cmb_ds4_speed_, CB_SETCURSEL, ds4_speed_to_combo_idx(cfg_.ds4_speed_mode), 0);
        }
        if (cmb_m5_profile_) {
            ::SendMessageW(cmb_m5_profile_, CB_SETCURSEL, m5_profile_to_combo_idx(cfg_.m5_behavior_profile), 0);
        }
        repopulate_personal_profile_combo(cfg_.config_path.empty() ? fs::path{} : fs::path(utf8_to_wide(cfg_.config_path)));
        set_ctrl_text(edt_host_, utf8_to_wide(cfg_.host));
        set_ctrl_text(edt_port_, std::to_wstring(cfg_.port));
        set_ctrl_text(cmb_ctx_, std::to_wstring(cfg_.max_context));
        ::SendMessageW(cmb_mem_, CB_SETCURSEL,
                       prefs_.memory_profile == MemoryProfile::Standard ? 1 : (prefs_.memory_profile == MemoryProfile::LowRam ? 2 : 0), 0);
        update_mem_diag();

        if (cmb_temp_) {
            if (!cfg_.has_default_temperature) {
                ::SendMessageW(cmb_temp_, CB_SETCURSEL, 0, 0);
            } else {
                set_ctrl_text(cmb_temp_, utf8_to_wide(format_double_compact(cfg_.default_temperature)));
            }
        }
        if (cmb_reasoning_) {
            const bool is_m5_ui = (inferred_fk == FactoryProfileKind::M5) || is_m5_config_hint(cfg_);
            repopulate_reasoning_combo(is_m5_ui);
            if (is_m5_ui) {
                ::SendMessageW(cmb_reasoning_, CB_SETCURSEL, m5_effort_to_combo_idx(cfg_.default_reasoning_effort), 0);
            } else {
                ::SendMessageW(cmb_reasoning_, CB_SETCURSEL,
                               reasoning_to_combo_idx(cfg_.reasoning_budget_tokens, cfg_.default_enable_thinking_off), 0);
            }
        }

        ::SendMessageW(chk_lg_en_, BM_SETCHECK, cfg_.lang_guard_enabled ? BST_CHECKED : BST_UNCHECKED, 0);
        ::SendMessageW(chk_ephemeral_, BM_SETCHECK, cfg_.ephemeral ? BST_CHECKED : BST_UNCHECKED, 0);
        ::SendMessageW(cmb_lg_mode_, CB_SETCURSEL, (cfg_.lang_guard_mode == "ja") ? 1 : 0, 0);

        ::SendMessageW(chk_cv_en_, BM_SETCHECK, cfg_.cvec_enabled ? BST_CHECKED : BST_UNCHECKED, 0);
        ::SendMessageW(chk_cv_preset_, BM_SETCHECK, cfg_.cvec_use_preset ? BST_CHECKED : BST_UNCHECKED, 0);
        set_ctrl_text(edt_cv_path_, utf8_to_wide(cfg_.cvec_path));
        ++ui_programmatic_depth_;
        set_ctrl_text(edt_cv_scale_, utf8_to_wide(format_double_compact(cfg_.cvec_scale)));
        --ui_programmatic_depth_;
        ::SendMessageW(cmb_cv_mode_, CB_SETCURSEL, cfg_.cvec_mode == "add" ? 1 : 0, 0);
        ::SendMessageW(cmb_cv_dir_, CB_SETCURSEL, cfg_.cvec_dir == "shared" ? 1 : 0, 0);

        ::SendMessageW(chk_loop_en_, BM_SETCHECK,
                       (!cfg_.loop_adapter.empty() && normalize_loop_mode(cfg_.loop_mode) != "off") ? BST_CHECKED : BST_UNCHECKED, 0);
        ::SendMessageW(cmb_loop_mode_, CB_SETCURSEL,
                       normalize_loop_mode(cfg_.loop_mode) == "fixed" ? (cfg_.loop_passes == 2 ? 2 : 1) : 0, 0);
        set_ctrl_text(edt_loop_adapter_, utf8_to_wide(cfg_.loop_adapter));

        update_cvec_preset_display();
        update_hardware_diagnosis(false);
        update_option_enable_state();
    }

    void sync_config_from_ui(bool resolve_pack = true) {
        cfg_.host = wide_to_utf8(get_ctrl_text(edt_host_));
        try { cfg_.port = std::stoi(wide_to_utf8(get_ctrl_text(edt_port_))); } catch (...) {}
        try { cfg_.max_context = std::stoi(wide_to_utf8(get_ctrl_text(cmb_ctx_))); } catch (...) {}

        // Default temperature (auto or numeric 0.0..2.0)
        if (cmb_temp_) {
            std::wstring wraw = get_ctrl_text(cmb_temp_);
            const int tsel = static_cast<int>(::SendMessageW(cmb_temp_, CB_GETCURSEL, 0, 0));
            if (tsel >= 0) {
                const LRESULT tlen = ::SendMessageW(cmb_temp_, CB_GETLBTEXTLEN, static_cast<WPARAM>(tsel), 0);
                if (tlen > 0 && tlen < 128) {
                    std::wstring lb(static_cast<size_t>(tlen) + 1, L'\0');
                    if (::SendMessageW(cmb_temp_, CB_GETLBTEXT, static_cast<WPARAM>(tsel),
                                       reinterpret_cast<LPARAM>(lb.data())) != CB_ERR) {
                        lb.resize(static_cast<size_t>(tlen));
                        wraw = std::move(lb);
                    }
                }
            }
            std::string t_raw = wide_to_utf8(wraw);
            while (!t_raw.empty() && (t_raw.front() == ' ' || t_raw.front() == '\t')) t_raw.erase(t_raw.begin());
            while (!t_raw.empty() && (t_raw.back() == ' ' || t_raw.back() == '\t')) t_raw.pop_back();
            const std::string t_low = to_lower_ascii(t_raw);
            if (t_raw.empty() || t_low == "auto" || t_raw.find("自動") != std::string::npos) {
                cfg_.has_default_temperature = false;
            } else {
                try {
                    const double tv = std::stod(t_raw);
                    if (std::isfinite(tv) && tv >= 0.0 && tv <= 2.0) {
                        cfg_.has_default_temperature = true;
                        cfg_.default_temperature = tv;
                    }
                } catch (...) {}
            }
        }
        // Reasoning budget tokens / thinking OFF (or M5 Reasoning Effort / instant reply)
        if (cmb_reasoning_) {
            const int ridx = static_cast<int>(::SendMessageW(cmb_reasoning_, CB_GETCURSEL, 0, 0));
            if (reasoning_combo_is_m5_) {
                cfg_.default_reasoning_effort = combo_idx_to_m5_effort(ridx);
            } else {
                combo_idx_to_reasoning(ridx, cfg_.reasoning_budget_tokens, cfg_.default_enable_thinking_off);
            }
        }
        // ArcHitecture-X 4-tier Speed Mode
        if (cmb_ds4_speed_) {
            const int sidx = static_cast<int>(::SendMessageW(cmb_ds4_speed_, CB_GETCURSEL, 0, 0));
            cfg_.ds4_speed_mode = combo_idx_to_ds4_speed(sidx);
        }
        if (cmb_m5_profile_ && is_m5_config_hint(cfg_)) {
            const int midx = static_cast<int>(::SendMessageW(cmb_m5_profile_, CB_GETCURSEL, 0, 0));
            cfg_.m5_behavior_profile = combo_idx_to_m5_profile(midx);
            if (midx != 0) cfg_.has_m5_behavior_profile = true;
        }

        // keepwarm_s is intentionally hidden from UI and kept safely at internal value:
        //   - ArcHitecture-X (DeepSeek-V4.1-Flash-1214) uses built-in ServeEvictionGuard -> 0s (disabled)
        //   - Qwen3.8 / Qwen4 profiles -> default 25s
        const bool is_ds4_ui = is_deepseek41_config_hint(cfg_);
        if (is_ds4_ui) {
            cfg_.has_ds4_speed_mode = true;
            if (cfg_.keepwarm_s < 0.0 || cfg_.keepwarm_s > 45.0) cfg_.keepwarm_s = 0.0;
        } else {
            if (cfg_.keepwarm_s <= 0.0 || cfg_.keepwarm_s > 45.0) cfg_.keepwarm_s = 25.0;
        }

        // Adaptive Loop: read before the pack sync so sync_pack_companions can force it off for non-Qwen4 packs.
        cfg_.loop_adapter = wide_to_utf8(get_ctrl_text(edt_loop_adapter_));
        {
            const bool loop_on = (::SendMessageW(chk_loop_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
            const int lm = static_cast<int>(::SendMessageW(cmb_loop_mode_, CB_GETCURSEL, 0, 0));
            cfg_.loop_mode = !loop_on ? "off" : (lm >= 1 ? "fixed" : "auto");
            cfg_.loop_passes = (lm == 2) ? 2 : 3;
        }

        bool pack_changed = false;
        int pidx = static_cast<int>(::SendMessageW(cmb_pack_, CB_GETCURSEL, 0, 0));
        if (pidx >= 0 && static_cast<size_t>(pidx) < packs_.size()) {
            std::string new_pack = wide_to_utf8(packs_[pidx].wstring());
            pack_changed = (new_pack != cfg_.pack_dir);
            cfg_.pack_dir = new_pack;
            if (pack_changed) {
                cfg_.cvec_scale_explicit = false;
            }
            if (resolve_pack && !cfg_.pack_dir.empty()) {
                std::vector<std::string> notes;
                const fs::path mroot = resolve_models_root(prefs_, root_dir_);
                const double phys_gib =
                    env_.ram.total_phys > 0 ? (static_cast<double>(env_.ram.total_phys) / static_cast<double>(kGiB)) : 0.0;
                const bool uma_compact = prefer_uma_compact_mg(hw_snap_.gpu.is_igpu_uma || env_.is_igpu_uma, phys_gib);
                if (sync_pack_companions(cfg_, root_dir_, &notes, mroot, M5DefaultAssetPaths{}, MgDefaultAssetPaths{},
                                         uma_compact) &&
                    pack_changed) {
                    for (const auto& n : notes) {
                        append_log_ui(L"[launcher] モデル連動同期: " + utf8_to_wide(n));
                    }
                }
            }
        }

        cfg_.ephemeral = (::SendMessageW(chk_ephemeral_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        cfg_.lang_guard_enabled = (::SendMessageW(chk_lg_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        int lg_idx = static_cast<int>(::SendMessageW(cmb_lg_mode_, CB_GETCURSEL, 0, 0));
        cfg_.lang_guard_mode = cfg_.lang_guard_enabled ? ((lg_idx == 1) ? "ja" : "auto") : "off";

        cfg_.cvec_enabled = (::SendMessageW(chk_cv_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        cfg_.cvec_use_preset = (::SendMessageW(chk_cv_preset_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        cfg_.cvec_path = wide_to_utf8(get_ctrl_text(edt_cv_path_));
        if (!pack_changed) {
            try {
                double sc = std::stod(wide_to_utf8(get_ctrl_text(edt_cv_scale_)));
                if (std::isfinite(sc) && std::fabs(sc - cfg_.cvec_scale) > 1e-9) {
                    cfg_.cvec_scale = sc;
                    cfg_.cvec_scale_explicit = true;
                }
            } catch (...) {}
        }
        int cm = static_cast<int>(::SendMessageW(cmb_cv_mode_, CB_GETCURSEL, 0, 0));
        cfg_.cvec_mode = (cm == 1) ? "add" : "project";
        int cd = static_cast<int>(::SendMessageW(cmb_cv_dir_, CB_GETCURSEL, 0, 0));
        cfg_.cvec_dir = (cd == 1) ? "shared" : "per-layer";
    }

    void update_mem_diag() {
        const RamStatus ram = query_ram_status();
        const RamDiagnosis d = classify_ram(ram);
        const MemoryProfile res = resolve_memory_profile(prefs_.memory_profile, ram);
        std::wstring t = utf8_to_wide(d.summary_ja) + L" | 適用: " + utf8_to_wide(memory_profile_label_ja(res));
        if (d.commit_warning) t += L" | ⚠ ページファイル 32 GB 以上を推奨";
        set_ctrl_text(lbl_mem_diag_, t);
    }

    void on_memory_profile_changed() {
        const int idx = static_cast<int>(::SendMessageW(cmb_mem_, CB_GETCURSEL, 0, 0));
        prefs_.memory_profile = (idx == 1) ? MemoryProfile::Standard : (idx == 2 ? MemoryProfile::LowRam : MemoryProfile::Auto);
        std::string perr;
        save_launcher_prefs(root_dir_, prefs_, &perr);
        const MemoryProfile res = resolve_memory_profile(prefs_.memory_profile, query_ram_status());
        if (res == MemoryProfile::LowRam) {
            sync_config_from_ui(false);
            std::vector<std::string> notes;
            apply_low_ram_serve_defaults(cfg_, true, &notes);
            set_ctrl_text(cmb_ctx_, std::to_wstring(cfg_.max_context));
            for (const auto& n : notes) append_log_ui(L"[launcher] ArcHitecture-L 既定適用: " + utf8_to_wide(n));
        }
        append_log_ui(L"[launcher] メモリ構成: " + utf8_to_wide(memory_profile_label_ja(prefs_.memory_profile)) +
                      L" -> " + utf8_to_wide(memory_profile_label_ja(res)));
        update_mem_diag();
    }

    void update_cvec_preset_display() {
        const fs::path mroot = resolve_models_root(prefs_, root_dir_);
        cvec_preset_ = detect_verified_cvec_preset(cfg_, root_dir_, mroot);

        // Keep scale edit box synchronized with GGUF recommended_scale (or M5 default 1.25)
        // whenever the user has not explicitly edited a manual scale override.
        if (cfg_.cvec_use_preset && !cfg_.cvec_scale_explicit && cvec_preset_.eligible) {
            const double target_sc = cvec_preset_.has_recommended_scale
                                         ? cvec_preset_.scale
                                         : ((cvec_preset_.kind == VerifiedModelKind::VerifiedMistral5Normal)
                                                ? cvec_preset_.scale
                                                : 1.0);
            if (std::isfinite(target_sc)) {
                const std::wstring want_txt = utf8_to_wide(format_double_compact(target_sc));
                if (std::fabs(cfg_.cvec_scale - target_sc) > 1e-6 ||
                    (edt_cv_scale_ && get_ctrl_text(edt_cv_scale_) != want_txt)) {
                    cfg_.cvec_scale = target_sc;
                    if (edt_cv_scale_) {
                        ++ui_programmatic_depth_;
                        set_ctrl_text(edt_cv_scale_, want_txt);
                        --ui_programmatic_depth_;
                    }
                }
            }
        }

        const bool is_m5_lg = is_m5_config_hint(cfg_) ||
                              (cvec_preset_.kind == VerifiedModelKind::VerifiedMistral5Normal);
        if (is_m5_lg) {
            set_ctrl_text(lbl_lg_badge_, L"不要（M5 ネイティブ対応・非 CP932 混入 0）");
        } else {
            int lg_idx = static_cast<int>(::SendMessageW(cmb_lg_mode_, CB_GETCURSEL, 0, 0));
            std::wstring lg_m = (lg_idx == 1) ? L"ja（常時抑制）" : L"auto（日本語時のみ自動抑制）";
            set_ctrl_text(lbl_lg_badge_, L"適用モード: " + lg_m);
        }

        auto set_info = [this](const std::wstring& t) { cvec_info_base_ = t; };
        std::wstring mlabel = utf8_to_wide(cvec_preset_.model_label);
        if (cvec_preset_.expected_dim > 0) {
            mlabel += L" [" + std::to_wstring(cvec_preset_.expected_dim) + L"d, L" +
                      std::to_wstring(cvec_preset_.layer_start) + L".." +
                      std::to_wstring(cvec_preset_.layer_end) + L"]";
        }
        if (cvec_preset_.eligible) {
            if (cfg_.cvec_use_preset) {
                if (cvec_preset_.has_default_gguf) {
                    std::wstring scale_note = cvec_preset_.has_recommended_scale
                                                  ? (L" (推奨scale=" + utf8_to_wide(format_double_compact(cvec_preset_.scale)) + L")")
                                                  : L"";
                    set_info(L"判定: " + mlabel + L" | 既定ベクトル検出済み: " +
                             cvec_preset_.default_gguf_path.filename().wstring() + scale_note);
                } else {
                    set_info(L"判定: " + mlabel + L" | 未配置（下の自動生成ボタンまたは起動時に自動作成可）");
                }
            } else {
                set_info(L"判定: " + mlabel + L" | 詳細カスタムモード");
            }
        } else if (cvec_preset_.kind == VerifiedModelKind::UnsupportedDeepSeek41) {
            set_info(L"判定: " + mlabel + L"（カスタムGGUFまたは自己校正で 5120d Control Vector を適用可能・ServeEvictionGuard 内蔵）");
        } else if (cvec_preset_.kind == VerifiedModelKind::AlreadyAbliterated) {
            set_info(L"判定: " + mlabel + L"（通常版モデルの選択を推奨・カスタムGGUFのみ可）");
        } else {
            set_info(L"判定: " + mlabel + L"（シンプル設定対象外・カスタムGGUFまたは自動生成を利用）");
        }
        apply_cvec_info_label();
    }

    // Cached header inspection for the custom GGUF path (keyed by path + mtime).
    const CvecGgufInspectResult* cached_cvec_inspect(const fs::path& p) {
        std::error_code ec;
        if (p.empty() || !fs::is_regular_file(p, ec)) {
            cvec_insp_valid_ = false;
            return nullptr;
        }
        const auto mt = fs::last_write_time(p, ec);
        if (!cvec_insp_valid_ || cvec_insp_path_ != p || (!ec && cvec_insp_mtime_ != mt)) {
            cvec_insp_cache_ = inspect_cvec_gguf_header(p);
            cvec_insp_path_ = p;
            cvec_insp_mtime_ = ec ? fs::file_time_type{} : mt;
            cvec_insp_valid_ = true;
        }
        return cvec_insp_cache_.ok ? &cvec_insp_cache_ : nullptr;
    }

    // Composes the model-info label: base text + Rank-2 linked-scale status (when applicable).
    void apply_cvec_info_label() {
        if (!lbl_cv_model_info_) return;
        std::string r2;
        if (cfg_.cvec_use_preset && cvec_preset_.eligible && cvec_preset_.has_default_gguf) {
            if (cvec_preset_.rank >= 2) {
                double cur = cvec_preset_.scale;
                if (cfg_.cvec_scale_explicit || std::fabs(cfg_.cvec_scale - 1.0) > 1e-6) cur = cfg_.cvec_scale;
                try {
                    const double v = std::stod(wide_to_utf8(get_ctrl_text(edt_cv_scale_)));
                    if (std::isfinite(v)) cur = v;
                } catch (...) {}
                r2 = format_cvec_rank2_status(cur, cvec_preset_.layer_start,
                                              cvec_preset_.layer_end, cvec_preset_.rank,
                                              cvec_preset_.scale2_ratio);
            }
        } else if (!cfg_.cvec_path.empty()) {
            const CvecGgufInspectResult* insp = cached_cvec_inspect(fs::path(utf8_to_wide(cfg_.cvec_path)));
            if (insp && insp->rank >= 2) {
                double cur = cfg_.cvec_scale;
                try {
                    const double v = std::stod(wide_to_utf8(get_ctrl_text(edt_cv_scale_)));
                    if (std::isfinite(v)) cur = v;
                } catch (...) {}
                const int lo = (insp->meta_layer_start >= 1) ? insp->meta_layer_start : std::max(1, insp->min_layer);
                const int hi = (insp->meta_layer_end >= lo) ? insp->meta_layer_end : insp->max_layer;
                r2 = format_cvec_rank2_status(cur, lo, hi, insp->rank, insp->scale2_ratio);
            }
        }
        std::wstring text = cvec_info_base_;
        if (!r2.empty()) text += L" | " + utf8_to_wide(r2);
        set_ctrl_text(lbl_cv_model_info_, text);
    }

    void update_option_enable_state() {
        const bool idle = (mode_ == RunMode::Idle);

        // Action buttons
        ::EnableWindow(btn_start_, idle && env_.ready_to_launch());
        ::EnableWindow(btn_stop_, mode_ == RunMode::ServerRunning || mode_ == RunMode::Building);
        ::EnableWindow(btn_model_setup_, idle);
        ::EnableWindow(btn_model_cancel_, mode_ == RunMode::ModelSetup);
        ::EnableWindow(cmb_onboard_, idle);
        ::EnableWindow(btn_build_, idle && (env_.ready_to_build() || env_.ready_to_build_cpu_only()));
        ::EnableWindow(btn_rescan_, idle);
        if (!is_process_elevated()) ::EnableWindow(btn_admin_, idle);

        // Lock hint on Main tab so running-state lock is unmistakable
        if (mode_ == RunMode::ServerRunning) {
            set_ctrl_text(lbl_lock_hint_, L"稼働中 — 設定ロック中（変更するには一度停止してください）");
        } else if (mode_ == RunMode::Building) {
            set_ctrl_text(lbl_lock_hint_, L"ビルド実行中 — 設定ロック中");
        } else if (mode_ == RunMode::ModelSetup) {
            set_ctrl_text(lbl_lock_hint_, L"モデル導入中 — 設定ロック中（[環境・ビルド] タブで中断できます）");
        } else if (mode_ == RunMode::CvecCalibrate) {
            set_ctrl_text(lbl_lock_hint_, L"Control Vector 自動生成中 — 設定ロック中（[詳細設定] タブで中断できます）");
        } else {
            set_ctrl_text(lbl_lock_hint_, env_.ready_to_launch()
                                              ? L"起動準備完了（停止中）"
                                              : L"未ビルドまたは環境不足（[環境・ビルド] タブを確認してください）");
        }

        // Strict running-state lock: disable EVERY setting that cannot change while running
        ::EnableWindow(cmb_factory_, idle);
        ::EnableWindow(btn_ds4_guide_, idle);
        ::EnableWindow(cmb_personal_, idle);
        ::EnableWindow(btn_personal_new_, idle);
        const fs::path sel_personal = selected_personal_profile_path();
        const bool can_edit_personal = idle && !sel_personal.empty() && is_personal_profile_path(root_dir_, sel_personal);
        ::EnableWindow(btn_personal_overwrite_, can_edit_personal);
        ::EnableWindow(btn_personal_delete_, can_edit_personal);
        ::EnableWindow(cmb_pack_, idle);
        ::EnableWindow(edt_host_, idle);
        ::EnableWindow(edt_port_, idle);
        ::EnableWindow(cmb_ctx_, idle);
        ::EnableWindow(cmb_mem_, idle);
        ::EnableWindow(cmb_temp_, idle);
        ::EnableWindow(cmb_reasoning_, idle);
        const bool is_m5_pack =
            (cvec_preset_.kind == VerifiedModelKind::VerifiedMistral5Normal) ||
            (classify_model_pack(fs::path(utf8_to_wide(cfg_.pack_dir)), cfg_.native_gguf).kind ==
             ModelPackKind::Mistral5_Nano) ||
            is_m5_config_hint(cfg_);
        repopulate_reasoning_combo(is_m5_pack);
        if (is_m5_pack) {
            cfg_.lang_guard_enabled = false;
            cfg_.lang_guard_mode = "off";
            ::SendMessageW(chk_lg_en_, BM_SETCHECK, BST_UNCHECKED, 0);
        }
        ::EnableWindow(chk_lg_en_, idle && !is_m5_pack);
        ::EnableWindow(chk_ephemeral_, idle);

        // v1.13.0: ArcHitecture-X (DeepSeek-V4.1 5120d) & ArcHitecture-M5 (3072d) support Control Vector (default strictly OFF).
        // Adaptive Loop remains Qwen4-only; X 4-tier Speed Mode is active when ArcHitecture-X is selected.
        const bool is_ds4_pack =
            !is_m5_pack &&
            ((cvec_preset_.kind == VerifiedModelKind::VerifiedDeepSeek41Normal) ||
             (classify_model_pack(fs::path(utf8_to_wide(cfg_.pack_dir)), cfg_.native_gguf).kind ==
              ModelPackKind::DeepSeek41_748B) ||
             is_deepseek41_config_hint(cfg_));
        ::EnableWindow(cmb_ds4_speed_, idle && is_ds4_pack);
        ::EnableWindow(cmb_m5_profile_, idle && is_m5_pack);
        if (active_tab_ == 0) {
            if (lbl_ds4_speed_) ::ShowWindow(lbl_ds4_speed_, is_m5_pack ? SW_HIDE : SW_SHOW);
            if (cmb_ds4_speed_) ::ShowWindow(cmb_ds4_speed_, is_m5_pack ? SW_HIDE : SW_SHOW);
            if (lbl_m5_profile_) ::ShowWindow(lbl_m5_profile_, is_m5_pack ? SW_SHOW : SW_HIDE);
            if (cmb_m5_profile_) ::ShowWindow(cmb_m5_profile_, is_m5_pack ? SW_SHOW : SW_HIDE);
        }
        ::EnableWindow(chk_cv_en_, idle);

        // Advanced tab controls
        ::EnableWindow(btn_models_dir_, idle);
        ::EnableWindow(btn_browse_pack_, idle);
        ::EnableWindow(cmb_profile_, idle);
        ::EnableWindow(btn_open_cfg_, idle);
        ::EnableWindow(btn_save_user_, idle);
        ::EnableWindow(btn_save_as_, idle);
        ::EnableWindow(cmb_lg_mode_, idle && !is_m5_pack);

        // Control Vector preset vs custom enablement (active when Control Vector is checked ON)
        const bool cv_on = (::SendMessageW(chk_cv_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        const bool can_simple = cvec_preset_.eligible;
        ::EnableWindow(chk_cv_preset_, idle && cv_on && can_simple);
        const bool use_simple = can_simple && (::SendMessageW(chk_cv_preset_, BM_GETCHECK, 0, 0) == BST_CHECKED);
        const bool custom_enabled = idle && cv_on && !use_simple;
        ::EnableWindow(edt_cv_path_, custom_enabled);
        ::EnableWindow(btn_cv_browse_, custom_enabled);
        // Scale remains directly editable even in simple preset mode so users can try e.g. 1.25 or 1.5 without leaving preset mode.
        ::EnableWindow(edt_cv_scale_, idle && cv_on);
        ::EnableWindow(cmb_cv_mode_, custom_enabled);
        ::EnableWindow(cmb_cv_dir_, custom_enabled);

        // Self-calibrated Control Vector generation panel (Qwen3.8 / Qwen4 / DeepSeek-V4.1 5120d)
        const bool is_calibrating = (mode_ == RunMode::CvecCalibrate);
        ::EnableWindow(cmb_cv_calib_preset_, idle);
        set_ctrl_text(btn_cv_calib_, is_calibrating ? L"■ 生成を中断" : L"⚙ 現在のモデルから自動生成");
        ::EnableWindow(btn_cv_calib_, is_calibrating || (idle && env_.has_model_pack && env_.has_engine_exe));

        // Adaptive Looped: Qwen4 packs only; non-Qwen4 forces it off so architec.exe never receives --loop-adapter.
        {
            const bool qwen4 = classify_model_pack(fs::path(utf8_to_wide(cfg_.pack_dir)), cfg_.native_gguf).kind ==
                               ModelPackKind::Qwen4_35B;
            if (!qwen4) {
                cfg_.loop_mode = "off";
                ::SendMessageW(chk_loop_en_, BM_SETCHECK, BST_UNCHECKED, 0);
            }
            const bool loop_on = (::SendMessageW(chk_loop_en_, BM_GETCHECK, 0, 0) == BST_CHECKED);
            ::EnableWindow(chk_loop_en_, idle && qwen4);
            ::EnableWindow(cmb_loop_mode_, idle && qwen4 && loop_on);
            ::EnableWindow(edt_loop_adapter_, idle && qwen4 && loop_on);
            ::EnableWindow(btn_loop_browse_, idle && qwen4 && loop_on);
        }

        // Build tab controls
        ::EnableWindow(cmb_preset_, idle);
        ::EnableWindow(chk_auto_start_, idle);

        for (HWND b : owner_btns_) ::InvalidateRect(b, nullptr, FALSE);
    }

    // Copies http://<host>:<port>/v1 as CF_UNICODETEXT (USER32 + KERNEL32 only).
    void copy_api_url_to_clipboard() {
        const std::wstring url = utf8_to_wide(build_api_base_url(cfg_.host, cfg_.port));
        bool ok = false;
        if (::OpenClipboard(hwnd_)) {
            ::EmptyClipboard();
            const size_t bytes = (url.size() + 1) * sizeof(wchar_t);
            if (HGLOBAL h = ::GlobalAlloc(GMEM_MOVEABLE, bytes)) {
                if (void* p = ::GlobalLock(h)) {
                    std::memcpy(p, url.c_str(), bytes);
                    ::GlobalUnlock(h);
                    if (::SetClipboardData(CF_UNICODETEXT, h)) ok = true;  // clipboard owns h on success
                }
                if (!ok) ::GlobalFree(h);
            }
            ::CloseClipboard();
        }
        append_log_ui(ok ? L"[launcher] API URL をクリップボードにコピーしました: " + url
                         : L"[launcher] ERROR: クリップボードへのコピーに失敗しました");
    }

    // Compact status of the 7 model slots (H x2, L, F/F-loop, S, X, M5).
    std::wstring format_model_onboarding() const {
        bool has_ud = false, has_iq3 = false, has_gyro = false, has_q4_f_pack = false, has_q4_s_pack = false;
        bool has_ds4_pack = false, has_m5_pack = false;
        for (const auto& pk : packs_) {
            const ModelPackInfo mi = classify_model_pack(pk);
            switch (mi.kind) {
                case ModelPackKind::UDIQ4XS: has_ud = true; break;
                case ModelPackKind::GSQRCOIQ3S: has_iq3 = true; break;
                case ModelPackKind::GyroMTQ20: has_gyro = true; break;
                case ModelPackKind::Qwen4_35B:
                    if (mi.canonical_dir_name == "qwen4_35b_a3b_ud_iq4_xs") {
                        has_q4_s_pack = true;
                    } else {
                        has_q4_f_pack = true;
                    }
                    break;
                case ModelPackKind::DeepSeek41_748B: has_ds4_pack = true; break;
                case ModelPackKind::Mistral5_Nano: has_m5_pack = true; break;
                default: break;
            }
        }
        std::error_code ec;
        const fs::path q4dir_f = root_dir_ / L"data" / L"models" / L"qwen4_35b_a3b_ud_q4_k_xl";
        const fs::path q4dir_s = root_dir_ / L"data" / L"models" / L"qwen4_35b_a3b_ud_iq4_xs";
        const bool has_q4_f_gguf =
            fs::is_regular_file(q4dir_f / L"Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", ec) &&
            fs::is_regular_file(q4dir_f / L"Qwen4-35B-A3B-engram-Q8_0.gguf_file", ec);
        const bool has_q4_s_gguf =
            fs::is_regular_file(q4dir_s / L"Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", ec) &&
            fs::is_regular_file(q4dir_s / L"Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", ec);
        const Ds4AssetStatus ds4_st = env_.ds4_assets.has_pack_dir
                                          ? env_.ds4_assets
                                          : inspect_ds4_pack_assets(
                                                &cfg_, root_dir_,
                                                static_cast<double>(env_.ram.total_phys) / (1024.0 * 1024.0 * 1024.0));
        has_ds4_pack = has_ds4_pack || ds4_st.has_pack_dir;
        std::wstring ds4_tag;
        if (ds4_st.ready()) {
            ds4_tag = L"導入済み (Dual-NVMe ミラー/Engram/DSpark/Vision OK・64GB RAM 推奨)";
        } else if (has_ds4_pack) {
            ds4_tag = L"一部未配置 (";
            bool first = true;
            auto add_m = [&](const wchar_t* s) {
                if (!first) ds4_tag += L"/";
                ds4_tag += s;
                first = false;
            };
            if (!ds4_st.has_mirror_experts) add_m(L"X:ミラー");
            if (!ds4_st.has_engram_gguf) add_m(L"Engram");
            if (!ds4_st.has_dspark_gguf) add_m(L"DSpark");
            if (!ds4_st.has_mmproj_q8) add_m(L"mmproj");
            ds4_tag += L"不足・64GB RAM 推奨)";
        } else {
            ds4_tag = L"未導入 (64GB RAM + Dual-NVMe 推奨)";
        }
        auto mk = [](bool b) -> const wchar_t* { return b ? L"導入済み" : L"未導入"; };
        std::wstring t = L"\r\n\r\n[モデル7枠]\r\n";
        t += std::wstring(L"  UD-IQ4_XS        : ") + mk(has_ud) + L"  [ArcHitecture-H]\r\n";
        t += std::wstring(L"  GSQ-RCO-IQ3_S    : ") + mk(has_iq3) + L"  [ArcHitecture-H]\r\n";
        t += std::wstring(L"  Gyro-M-TQ2_0     : ") + mk(has_gyro) + L"  [ArcHitecture-L]\r\n";
        t += L"  Qwen4-35B-A3B(F) : " +
             std::wstring(has_q4_f_pack ? L"導入済み" : (has_q4_f_gguf ? L"GGUF 取得済み (未パック変換)" : L"未導入")) +
             L"  [ArcHitecture-F / F-loop]\r\n";
        t += L"  Qwen4-35B-A3B(S) : " +
             std::wstring(has_q4_s_pack ? L"導入済み" : (has_q4_s_gguf ? L"GGUF 取得済み (未パック変換)" : L"未導入")) +
             L"  [ArcHitecture-S]\r\n";
        t += L"  DeepSeek-V4.1    : " + ds4_tag + L"  [ArcHitecture-X]\r\n";
        t += std::wstring(L"  Mistral 5 Nano   : ") + mk(has_m5_pack) + L"  [ArcHitecture-M5 / テキスト専用]";
        if (!(has_ud && has_iq3 && has_gyro && (has_q4_f_pack || has_q4_f_gguf) && (has_q4_s_pack || has_q4_s_gguf) && has_m5_pack))
            t += L"\r\n  未導入のモデルは下の [モデル選択導入] または download_model.bat --model <ud-iq4-xs|iq3-s|gyro-m|qwen4-35b-a3b|qwen4-35b-a3b-iq4-xs|m5-nano|auto> で取得できます。";
        return t;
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

        repopulate_profile_combo(cfg_.config_path.empty() ? fs::path{} : fs::path(utf8_to_wide(cfg_.config_path)));
        repopulate_personal_profile_combo(cfg_.config_path.empty() ? fs::path{} : fs::path(utf8_to_wide(cfg_.config_path)));
        repopulate_pack_combo();
        update_cvec_preset_display();

        env_ = detect_environment(root_dir_, &cfg_, true);
        update_hardware_diagnosis(true);

        auto short_dir = [](const fs::path& p) -> std::wstring {
            return p.empty() ? L"未検出" : p.parent_path().filename().wstring();
        };
        const std::wstring pack_display =
            env_.has_model_pack
                ? utf8_to_wide(format_pack_display_label(env_.model_pack_path, cfg_.native_gguf))
                : L"未検出";
        std::wstring pack_tag = env_.has_model_pack ? (L"OK(" + pack_display + L")") : L"未検出";
        std::wstring eng_tag  = env_.has_engine_exe ? (L"OK(" + short_dir(env_.engine_exe) + L")") : L"未検出";
        std::wstring srv_tag  = env_.has_server_py ? (L"OK(" + env_.serve_pythonpath.filename().wstring() + L")") : L"未検出";
        std::wstring gguf_tag = cfg_.native_gguf.empty() ? L"-" : (env_.has_native_gguf ? L"OK" : L"未検出");

        const bool is_m5_env = is_m5_config_hint(cfg_);
        set_ctrl_text(lbl_env_summary_,
                      L"Engine=" + eng_tag +
                          L" | Vision=" + (is_m5_env ? std::wstring(L"非対応(M5)") : (env_.has_vision_exe ? std::wstring(L"OK") : std::wstring(L"未検出"))) +
                          L" | .venv=" + (env_.has_venv_python ? L"OK" : L"未検出") +
                          L" | Serve=" + srv_tag + L" | Pack=" + pack_tag + L" | GGUF=" + gguf_tag +
                          L" | Loop=" + (env_.has_loop_adapter ? L"OK" : L"-"));

        std::wstring detail;
        detail += L"Engine      : " + (env_.has_engine_exe ? env_.engine_exe.wstring() : L"未検出 (" + utf8_to_wide(cfg_.exe) + L")") + L"\r\n";
        detail += L"Vision      : " + (is_m5_env ? std::wstring(L"非対応 (テキスト専用)") : (env_.has_vision_exe ? env_.vision_exe.wstring() : std::wstring(L"未検出"))) + L"\r\n";
        detail += L"Python .venv: " + (env_.has_venv_python ? env_.python_exe.wstring() : L"未検出") + L"\r\n";
        detail += L"Serve Layer : " + (env_.has_server_py ? env_.server_py.wstring() : L"未検出") + L"\r\n";
        detail += L"Models Root : " + resolve_models_root(prefs_, root_dir_).wstring() + L"\r\n";
        detail += L"Model       : " + pack_display + L"\r\n";
        detail += L"Model Pack  : " + (env_.has_model_pack ? env_.model_pack_path.wstring() : L"未検出 (" + utf8_to_wide(cfg_.pack_dir) + L")") + L"\r\n";
        detail += L"Native GGUF : " + (env_.has_native_gguf ? env_.native_gguf_path.wstring() : (cfg_.native_gguf.empty() ? L"-" : L"未検出")) + L"\r\n";
        detail += L"Model Class : " + utf8_to_wide(cvec_preset_.model_label) + L"\r\n";
        detail += L"Loop Adapter: " + (env_.has_loop_adapter ? utf8_to_wide(env_.loop_adapter_path) : std::wstring(L"未配置 (任意)")) + L"\r\n";
        detail += L"Default CVec: " + (cvec_preset_.has_default_gguf ? cvec_preset_.default_gguf_path.wstring() : L"未配置 / 対象外") + L"\r\n";
        detail += L"Active Cfg  : " + (cfg_.config_path.empty() ? L"(未保存)" : utf8_to_wide(cfg_.config_path)) + L"\r\n";
        detail += L"oneAPI      : " + (env_.has_oneapi_setvars ? env_.oneapi_setvars.wstring() : L"未検出") + L"\r\n";
        detail += L"CMake       : " + (env_.has_cmake ? env_.cmake_exe.wstring() : L"未検出") + L"\r\n";
        detail += L"Ninja       : " + (env_.has_ninja ? env_.ninja_exe.wstring() : L"未検出") + L"\r\n";
        detail += L"VS Tools    : " + (env_.has_vs_build_tools ? env_.vs_install_dir.wstring() : L"未検出") + L"\r\n";
        detail += L"CPU ISA     : " + utf8_to_wide(env_.cpu_isa.empty() ? std::string("unknown") : env_.cpu_isa);
        if (!env_.gpu_adapter_name.empty()) {
            detail += L"\r\nGPU Adapter : " + utf8_to_wide(env_.gpu_adapter_name);
            if (env_.is_igpu_uma) {
                detail += L" [iGPU UMA 検出 -> ArcHitecture-Small (32GB UMA, Qwen4-35B-A3B UD-IQ4_XS 推奨)]";
            }
        }
        {
            const RamDiagnosis rd = classify_ram(env_.ram);
            detail += L"\r\nRAM         : " + utf8_to_wide(rd.summary_ja);
            detail += L"\r\nMem Profile : " + utf8_to_wide(memory_profile_label_ja(prefs_.memory_profile)) + L" -> " +
                      utf8_to_wide(memory_profile_label_ja(resolve_memory_profile(prefs_.memory_profile, env_.ram)));
            if (!rd.warning_ja.empty()) detail += L"\r\n" + utf8_to_wide(rd.warning_ja);
        }
        detail += L"\r\nHW Diag     : " + utf8_to_wide(hw_diag_.banner_ja);
        if (hw_snap_.gpu.detected_via_dxgi || !hw_snap_.gpu.adapter_name.empty()) {
            wchar_t gb[128];
            std::swprintf(gb, sizeof(gb) / sizeof(gb[0]), L"%.1f GiB 専用VRAM (%s)",
                          hw_snap_.gpu.dedicated_vram_gib, hw_snap_.gpu.is_igpu_uma ? L"iGPU UMA" : L"dGPU");
            detail += L"\r\nGPU (DXGI)  : " + utf8_to_wide(hw_snap_.gpu.adapter_name) + L" / " + gb;
            const std::string cap_lbl = format_gpu_shared_cap_label(hw_snap_.gpu);
            if (!cap_lbl.empty()) {
                detail += L" / " + utf8_to_wide(cap_lbl);
            }
        }
        if (hw_snap_.primary_drive.valid) {
            wchar_t db[160];
            std::swprintf(db, sizeof(db) / sizeof(db[0]), L"%s | Disk #%d | %s | 空き %.1f GiB",
                          utf8_to_wide(hw_snap_.primary_drive.root_path).c_str(),
                          hw_snap_.primary_drive.device_number,
                          utf8_to_wide(hw_snap_.primary_drive.bus_type).c_str(),
                          hw_snap_.primary_drive.free_gib);
            detail += L"\r\nPrimary SSD : " + std::wstring(db);
        }
        if (hw_snap_.mirror_drive.valid) {
            wchar_t mb[160];
            std::swprintf(mb, sizeof(mb) / sizeof(mb[0]), L"%s | Disk #%d | %s | 空き %.1f GiB%s",
                          utf8_to_wide(hw_snap_.mirror_drive.root_path).c_str(),
                          hw_snap_.mirror_drive.device_number,
                          utf8_to_wide(hw_snap_.mirror_drive.bus_type).c_str(),
                          hw_snap_.mirror_drive.free_gib,
                          hw_diag_.same_physical_disk_for_mirror ? L" [⚠ 本体と同一物理SSD]" : L"");
            detail += L"\r\nMirror SSD  : " + std::wstring(mb);
        }
        detail += format_model_onboarding();
        update_mem_diag();
        set_ctrl_text(edt_env_detail_, detail);

        auto mark = [](bool ok) -> const wchar_t* { return ok ? L"OK" : L"未検出"; };
        std::wstring tc = L"ツールチェーン: oneAPI=" + std::wstring(mark(env_.has_oneapi_setvars)) +
                          L" | CMake=" + mark(env_.has_cmake) +
                          L" | Ninja=" + mark(env_.has_ninja) +
                          L" | VS BuildTools=" + mark(env_.has_vs_build_tools) +
                          L" | CPU ISA: " + utf8_to_wide(env_.cpu_isa.empty() ? std::string("unknown") : env_.cpu_isa);
        if (!env_.has_engine_exe) {
            tc += env_.ready_to_build()
                      ? L"  -> 未ビルド検出: 下の [⚙ オフラインビルド実行] で完結可能"
                      : L"  -> 未ビルド検出 (oneAPI / CMake / Ninja を確認してください)";
        }
        set_ctrl_text(lbl_toolchain_, tc);

        if (log_details) {
            append_log_ui(L"[env] Engine : " + (env_.has_engine_exe ? env_.engine_exe.wstring() : L"未検出"));
            append_log_ui(L"[env] Pack   : " + (env_.has_model_pack ? env_.model_pack_path.wstring() : L"未検出"));
            append_log_ui(L"[env] Model  : " + utf8_to_wide(cvec_preset_.model_label) +
                          (cvec_preset_.has_default_gguf ? (L" / 既定ベクトル=" + cvec_preset_.default_gguf_path.filename().wstring()) : L""));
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

        if (mode_ == RunMode::ModelSetup) {
            const std::string u8 = wide_to_utf8(line);
            const int pct = parse_model_download_progress(u8);
            if (pct >= 0) {
                ::SendMessageW(prg_build_, PBM_SETPOS, static_cast<WPARAM>(pct), 0);
                std::wstring shown = line;
                if (shown.rfind(L"[model] ", 0) == 0) shown.erase(0, 8);
                while (!shown.empty() && (shown.front() == L'\r' || shown.front() == L' ')) shown.erase(shown.begin());
                set_ctrl_text(lbl_model_status_, L"導入状況: " + shown);
                set_ctrl_text(lbl_status_, L"状態: モデル導入中 (" + std::to_wstring(pct) + L"%)");
                // Keep the log view readable: per-second progress lines are logged only every 5% (and on completion).
                if (u8.find("done:") == std::string::npos) {
                    const int bucket = pct / 5;
                    if (bucket == model_last_logged_bucket_) return;
                    model_last_logged_bucket_ = bucket;
                } else {
                    model_last_logged_bucket_ = -1;
                }
            }
        }

        if (mode_ == RunMode::CvecCalibrate) {
            const std::string u8 = wide_to_utf8(line);
            int pct = -1;
            std::string stage;
            std::string label;
            if (parse_cvec_calib_progress_dual(u8, cvec_calib_phase_, pct, &stage, &label) && pct >= 0) {
                pct = std::max(cvec_calib_last_pct_, pct);
                cvec_calib_last_pct_ = pct;
                ::SendMessageW(prg_cv_calib_, PBM_SETPOS, static_cast<WPARAM>(pct), 0);
                std::wstring shown = utf8_to_wide(label);
                set_ctrl_text(lbl_cv_calib_status_, L"生成中 (" + std::to_wstring(pct) + L"%): " + shown);
                set_ctrl_text(lbl_status_, L"状態: Control Vector 自動生成中 (" + std::to_wstring(pct) + L"%) " + shown);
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
                    latest_health_ = snap;
                }
                if (hwnd_) ::PostMessageW(hwnd_, WM_APP_HEALTH_UP, 0, 0);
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

    void flush_engine_log_tail() {
        for (const auto& ln : tailer_.poll()) {
            // Display-only: older rollback engine binaries still emit a legacy "strata:" log prefix; show it as "architec:"
            append_log_ui(L"[engine] " + format_engine_log_line_w(ln));
        }
    }

    bool ensure_setvars_env_captured() {
        if (setvars_captured_) return !cached_setvars_env_.empty();
        setvars_captured_ = true;
        if (!env_.has_oneapi_setvars) return false;
        append_log_ui(L"[launcher] Intel oneAPI 環境変数 (setvars.bat) を無窓取得中...");
        std::string serr;
        if (capture_oneapi_setvars_env(env_.oneapi_setvars, cached_setvars_env_, &serr)) {
            append_log_ui(L"[launcher] oneAPI 環境取得完了 (" +
                          std::to_wstring(cached_setvars_env_.size()) + L" 変数)");
            return true;
        }
        append_log_ui(L"[launcher] WARNING: setvars.bat 自動取得に失敗 (" + utf8_to_wide(serr) +
                      L")。フォールバック PATH を使用します。");
        return false;
    }

    void start_server() {
        if (mode_ != RunMode::Idle) return;
        sync_config_from_ui(true);
        update_cvec_preset_display();
        update_hardware_diagnosis(true);

        if (smoke_exit_ms_ == 0 && hw_diag_.severity != "ok") {
            std::wstring warn_msg = L"ハードウェア規模診断でオーバースペックまたは構成上の警告が検出されました。\r\n\r\n";
            for (const auto& w : hw_diag_.warnings) {
                warn_msg += L"・" + utf8_to_wide(w) + L"\r\n";
            }
            warn_msg += L"\r\n推奨プロファイル: " + utf8_to_wide(factory_profile_label_ja(hw_diag_.recommended_profile));
            warn_msg += L"\r\n\r\nこのまま起動を続行しますか？（性能低下・ページング増大・OOM の可能性があります）";
            const UINT icon = (hw_diag_.severity == "critical") ? MB_ICONERROR : MB_ICONWARNING;
            if (::MessageBoxW(hwnd_, warn_msg.c_str(), L"ハードウェア診断警告 — 起動確認",
                              MB_YESNO | icon | MB_DEFBUTTON2) != IDYES) {
                append_log_ui(L"[launcher] ハードウェア診断警告により起動をキャンセルしました。");
                return;
            }
        }

        LauncherConfig eff_cfg;
        std::string verr;
        if (!resolve_effective_cvec_config(cfg_, cvec_preset_, eff_cfg, &verr)) {
            const bool missing_cvec =
                cfg_.cvec_enabled &&
                ((cfg_.cvec_use_preset && cvec_preset_.eligible && !cvec_preset_.has_default_gguf) ||
                 (!cfg_.cvec_use_preset && cfg_.cvec_path.empty()));
            if (missing_cvec) {
                std::wstring dim_note;
                if (cvec_preset_.expected_dim > 0) {
                    dim_note = L" [" + std::to_wstring(cvec_preset_.expected_dim) + L"d, L" +
                               std::to_wstring(cvec_preset_.layer_start) + L".." +
                               std::to_wstring(cvec_preset_.layer_end) + L"]";
                }
                std::wstring prompt =
                    L"対応モデル用の Control Vector (.gguf) が未配置です。現在のモデルから自動生成しますか？（オフライン・外部モデル不要）\r\n\r\n"
                    L"対象モデル: " + utf8_to_wide(cvec_preset_.model_label) + dim_note +
                    L"\r\n完了後、推奨スケール・有効層範囲を自動反映してサーバーを起動します。";
                if (::MessageBoxW(hwnd_, prompt.c_str(), L"Control Vector 自動生成の確認",
                                  MB_YESNO | MB_ICONQUESTION) == IDYES) {
                    switch_tab(1);
                    start_cvec_calibration("over_refusal", {}, true);
                    return;
                }
                switch_tab(1);
                return;
            }
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"Control Vector 設定確認", MB_OK | MB_ICONWARNING);
            switch_tab(1);
            return;
        }
        // v1.4.0: ArcHitecture-L serve defaults when resolved profile is low-RAM (Auto on <= 40 GiB or explicit)
        const RamStatus ram_now = query_ram_status();
        const MemoryProfile mem_resolved = resolve_memory_profile(prefs_.memory_profile, ram_now);
        if (mem_resolved == MemoryProfile::LowRam) {
            std::vector<std::string> mem_notes;
            apply_low_ram_serve_defaults(eff_cfg, false, &mem_notes);
            for (const auto& n : mem_notes) append_log_ui(L"[launcher] ArcHitecture-L 既定適用: " + utf8_to_wide(n));
        }
        verr = validate_launcher_config(eff_cfg, false);
        if (!verr.empty()) {
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
            return;
        }
        if (eff_cfg.cvec_enabled && !validate_cvec_gguf_for_pack(eff_cfg, root_dir_, &verr)) {
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"Control Vector GGUF 検証エラー", MB_OK | MB_ICONWARNING);
            switch_tab(1);
            return;
        }

        if (!validate_loop_adapter_for_pack(eff_cfg, verr, root_dir_)) {
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"Adaptive Loop 設定確認", MB_OK | MB_ICONWARNING);
            switch_tab(1);
            return;
        }

        // Guard against duplicate server already listening on target port
        HealthSnapshot existing = poll_server_health(eff_cfg.host, eff_cfg.port, 400);
        if (existing.reachable) {
            std::wstring msg = L"ポート :" + std::to_wstring(eff_cfg.port) +
                               L" で既に別のサーバー（START-HERE*.bat 等）が稼働中です。\r\n"
                               L"既存サーバーを停止するか、別ポートを指定してから起動してください。";
            append_log_ui(L"[launcher] ERROR: ポート :" + std::to_wstring(eff_cfg.port) + L" は既に使用中です。");
            ::MessageBoxW(hwnd_, msg.c_str(), L"ポート使用中", MB_OK | MB_ICONWARNING);
            return;
        }

        refresh_environment(false, false);
        if (!env_.ready_to_launch()) {
            ::MessageBoxW(hwnd_,
                          L"実行環境が揃っていません（Engine / .venv / server.py / Model Pack）。\r\n"
                          L"[環境・ビルド] タブで状態を確認してください。",
                          L"起動不可", MB_OK | MB_ICONWARNING);
            switch_tab(2);
            return;
        }

        // Phase M5-7: safe automatic --pack-cache policy (SSD/NVMe + headroom check)
        active_m5_first_pack_build_ = false;
        active_m5_pack_cache_hit_ = false;
        if (is_m5_config_hint(eff_cfg)) {
            eff_cfg.lang_guard_enabled = false;
            eff_cfg.lang_guard_mode = "off";
            const fs::path base = eff_cfg.cwd.empty() ? root_dir_ : resolve_rel_path(root_dir_, eff_cfg.cwd);
            const fs::path m5_gg = !eff_cfg.m5_model_gguf.empty()
                                       ? resolve_rel_path(base, eff_cfg.m5_model_gguf)
                                       : find_m5_gguf_in_dir(resolve_rel_path(base, eff_cfg.pack_dir));
            const fs::path m5_dir = (!m5_gg.empty() && m5_gg.has_parent_path()) ? m5_gg.parent_path() : resolve_rel_path(base, eff_cfg.pack_dir);
            const fs::path pc_cand = (m5_dir / L"m5_v3_fastload.pack").lexically_normal();
            std::error_code pc_ec;
            const bool pc_exists = !m5_dir.empty() && fs::is_regular_file(pc_cand, pc_ec);
            const StorageDriveInfo drv = query_storage_drive_info(m5_dir);
            const M5PackCacheDecision pc_dec = evaluate_m5_pack_cache_policy(
                m5_dir, eff_cfg.m5_pack_cache_disabled, pc_exists, drv.valid, drv.is_sata_or_usb, drv.free_gib);
            if (pc_dec.use_pack_cache) {
                eff_cfg.pack_cache = wide_to_utf8(pc_dec.cache_path.wstring());
                active_m5_first_pack_build_ = !pc_dec.existing_cache;
                active_m5_pack_cache_hit_ = pc_dec.existing_cache;
            } else {
                eff_cfg.pack_cache.clear();
            }
            append_log_ui(L"[m5] パックキャッシュ判定: " + utf8_to_wide(pc_dec.reason_ja));
            if (eff_cfg.ready_timeout_s < 360) eff_cfg.ready_timeout_s = 900;
        }

        fs::path runtime_cfg = root_dir_ / L"logs" / L"launcher-active-config.json";
        if (eff_cfg.ephemeral && !cfg_.config_path.empty() && fs::exists(fs::path(utf8_to_wide(cfg_.config_path)))) {
            runtime_cfg = fs::path(utf8_to_wide(cfg_.config_path));
        } else {
            std::string serr;
            if (!save_config_file(runtime_cfg, eff_cfg, &serr)) {
                ::MessageBoxW(hwnd_, utf8_to_wide(serr).c_str(), L"実行設定書込失敗", MB_OK | MB_ICONERROR);
                return;
            }
        }

        ensure_setvars_env_captured();

        auto argv = build_server_argv(env_.python_exe.wstring(), env_.server_py.wstring(),
                                      runtime_cfg.wstring(), eff_cfg, L"architec");
        std::wstring cmdline = join_win_cmdline(argv);

        std::map<std::wstring, std::wstring> env_ov;
        env_ov[L"ZES_ENABLE_SYSMAN"] = L"1";
        env_ov[L"ARCHI_SKIP_DEVICE_TUNE"] = L"1";
        env_ov[L"ARCHI_ARENA_NO_REGISTER"] = L"1";
        apply_memory_profile_env(env_ov, prefs_.memory_profile, ram_now);
        if (eff_cfg.ephemeral) env_ov[L"ARCHI_EPHEMERAL"] = L"1";
        if (!env_.serve_pythonpath.empty()) {
            std::wstring cur_pp = get_env_wide(L"PYTHONPATH");
            env_ov[L"PYTHONPATH"] = cur_pp.empty()
                                        ? env_.serve_pythonpath.wstring()
                                        : (env_.serve_pythonpath.wstring() + L";" + cur_pp);
        }
        std::vector<std::wstring> extra_paths;
        if (cached_setvars_env_.empty()) {
            for (const auto& b : collect_oneapi_runtime_bins(env_.oneapi_root)) {
                extra_paths.push_back(b.wstring());
            }
        }

        if (!eff_cfg.ephemeral && !eff_cfg.log_path.empty()) {
            fs::path lp = resolve_rel_path(root_dir_, eff_cfg.log_path);
            tailer_.attach(lp);
        }

        std::string err;
        const auto* base_env_ptr = cached_setvars_env_.empty() ? nullptr : &cached_setvars_env_;
        if (!proc_.start(
                cmdline, root_dir_.wstring(), env_ov, extra_paths,
                [this](const std::wstring& ln) { enqueue_log_from_worker(ln); },
                [this](DWORD rc) {
                    if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
                },
                &err, base_env_ptr)) {
            append_log_ui(L"[launcher] ERROR: 起動失敗: " + utf8_to_wide(err));
            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"起動失敗", MB_OK | MB_ICONERROR);
            return;
        }

        mode_ = RunMode::ServerRunning;
        active_run_ephemeral_ = eff_cfg.ephemeral;
        std::wstring pack_short =
            utf8_to_wide(format_pack_display_label(fs::path(utf8_to_wide(eff_cfg.pack_dir)), eff_cfg.native_gguf));
        if (active_m5_first_pack_build_) {
            set_ctrl_text(lbl_status_, L"状態: 初回高速パック生成中 (約150秒 / 2回目以降15〜16秒) — PID=" + std::to_wstring(proc_.pid()));
        } else if (active_m5_pack_cache_hit_) {
            set_ctrl_text(lbl_status_, L"状態: 高速パックロード中 (約15〜16秒) — PID=" + std::to_wstring(proc_.pid()));
        } else {
            set_ctrl_text(lbl_status_, L"状態: 起動中... (" + pack_short + L" / PID=" + std::to_wstring(proc_.pid()) + L")");
        }
        append_log_ui(L"[launcher] サーバー起動開始 (黒窓なし / PID=" + std::to_wstring(proc_.pid()) + L")");
        append_log_ui(L"[launcher] Pack=" + pack_short +
                      L" | ctx=" + std::to_wstring(eff_cfg.max_context) +
                      L" | 日本語ガード=" + utf8_to_wide(eff_cfg.lang_guard_enabled ? eff_cfg.lang_guard_mode : "OFF") +
                      L" | ステアリング=" + (eff_cfg.cvec_enabled
                                                ? (L"ON (" + fs::path(utf8_to_wide(eff_cfg.cvec_path)).filename().wstring() +
                                                   L", scale=" + utf8_to_wide(format_double_compact(eff_cfg.cvec_scale)) + L")")
                                                : L"OFF") +
                      L" | Loop=" + ((!eff_cfg.loop_adapter.empty() && normalize_loop_mode(eff_cfg.loop_mode) != "off")
                                         ? utf8_to_wide(normalize_loop_mode(eff_cfg.loop_mode))
                                         : std::wstring(L"OFF")));
        ::SetTimer(hwnd_, TIMER_TAIL_LOG, 350, nullptr);
        start_health_poller(eff_cfg.host, eff_cfg.port);
        update_option_enable_state();
    }

    void start_build() {
        if (mode_ != RunMode::Idle) return;
        refresh_environment(false, false);
        int pidx = static_cast<int>(::SendMessageW(cmb_preset_, CB_GETCURSEL, 0, 0));
        BuildPreset preset = (pidx >= 0 && pidx < static_cast<int>(kBuildPresetOrder.size())) ? kBuildPresetOrder[static_cast<size_t>(pidx)]
                                                                                              : BuildPreset::GenericX86_64V3Release;
        if (preset != BuildPreset::CpuOnlyTools && !env_.ready_to_build()) {
            ::MessageBoxW(hwnd_,
                          L"フルビルドには Intel oneAPI (setvars.bat)・CMake・Ninja・ソースツリーが必要です。",
                          L"ツールチェーン不足", MB_OK | MB_ICONWARNING);
            return;
        }
        std::wstring cmdline = build_offline_compile_cmdline(env_, preset);
        const fs::path work = env_.source_dir.empty() ? root_dir_ : env_.source_dir;
        std::string err;
        if (!proc_.start(
                cmdline, work.wstring(), {}, {},
                [this](const std::wstring& ln) { enqueue_log_from_worker(L"[build] " + ln); },
                [this](DWORD rc) {
                    if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
                },
                &err)) {
            append_log_ui(L"[build] ERROR: ビルド起動失敗: " + utf8_to_wide(err));
            return;
        }
        mode_ = RunMode::Building;
        ::SendMessageW(prg_build_, PBM_SETPOS, 0, 0);
        set_ctrl_text(lbl_status_, L"状態: ビルド中 (プリセット: " + build_preset_id(preset) + L")...");
        append_log_ui(L"[build] オフラインビルド開始: " + build_preset_id(preset));
        update_option_enable_state();
    }

    void stop_current() {
        if (mode_ == RunMode::Idle) return;
        const RunMode prev = mode_;
        append_log_ui(L"[launcher] 停止要求を送信中 (グレースフル終了 → Job Object 保証)...");
        ::KillTimer(hwnd_, TIMER_TAIL_LOG);
        stop_health_poller();
        proc_.stop(8000);
        flush_engine_log_tail();
        tailer_.detach();
        if (prev == RunMode::CvecCalibrate) {
            cleanup_cvec_part_file(cvec_calib_out_path_);
            cvec_cancel_requested_ = false;
            cvec_auto_start_after_ = false;
            ::SendMessageW(prg_cv_calib_, PBM_SETPOS, 0, 0);
            set_ctrl_text(lbl_cv_calib_status_, L"生成を中断しました（一時ファイル削除済み）");
        }
        mode_ = RunMode::Idle;
        set_ctrl_text(lbl_status_, L"状態: 停止中");
        set_ctrl_text(lbl_metrics_, L"API: 停止中 | モデル: - | slots: - | VRAM: - | 日本語ガード: OFF | ステアリング: OFF");
        update_option_enable_state();
        append_log_ui(L"[launcher] クリーン終了完了 (子プロセス残存 0)");
    }

    void refresh_packs() { repopulate_pack_combo(); }

    // ---------------------------------------------------------------- Conversations tab
    void conv_target(std::string& host, int& port) const {
        host = wide_to_utf8(get_ctrl_text(edt_host_));
        if (host.empty()) host = cfg_.host;
        port = cfg_.port;
        try {
            const int p = std::stoi(wide_to_utf8(get_ctrl_text(edt_port_)));
            if (p > 0 && p < 65536) port = p;
        } catch (...) {}
    }

    // Background GET /v1/conversations -> WM_APP_CONV_LOADED. Workers touch only shared_ptr state + the HWND value.
    void refresh_conversations() {
        {
            std::lock_guard<std::mutex> lk(conv_shared_->mu);
            if (conv_shared_->fetch_busy) return;
            conv_shared_->fetch_busy = true;
        }
        set_ctrl_text(lbl_conv_summary_, L"会話: 取得中...");
        std::string host;
        int port = 0;
        conv_target(host, port);
        std::thread([alive = alive_, shared = conv_shared_, hwnd = hwnd_, host, port]() {
            ConversationListSnapshot snap = fetch_conversations_local(host, port, 2000);
            {
                std::lock_guard<std::mutex> lk(shared->mu);
                shared->snapshot = std::move(snap);
                shared->has_snapshot = true;
                shared->fetch_busy = false;
            }
            if (alive->load()) ::PostMessageW(hwnd, WM_APP_CONV_LOADED, 0, 0);
        }).detach();
    }

    void on_conv_loaded() {
        ConversationListSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(conv_shared_->mu);
            if (!conv_shared_->has_snapshot) return;
            snap = conv_shared_->snapshot;
            conv_shared_->has_snapshot = false;
        }
        ::SendMessageW(lst_conv_, LB_RESETCONTENT, 0, 0);
        conv_items_.clear();
        wchar_t b[64];
        if (!snap.ok) {
            set_ctrl_text(lbl_conv_summary_, L"会話: 取得失敗 — " + utf8_to_wide(snap.error));
            return;
        }
        if (!snap.enabled) {
            set_ctrl_text(lbl_conv_summary_, L"会話: 保存機能が無効です（conversation_save 未設定） | 接続: OK");
            return;
        }
        conv_items_ = snap.items;
        size_t longest = 0;
        for (const auto& it : conv_items_) {
            const std::wstring row = utf8_to_wide(format_conversation_list_row(it));
            longest = std::max(longest, row.size());
            ::SendMessageW(lst_conv_, LB_ADDSTRING, 0, reinterpret_cast<LPARAM>(row.c_str()));
        }
        ::SendMessageW(lst_conv_, LB_SETHORIZONTALEXTENT, static_cast<WPARAM>(longest * static_cast<size_t>(dp(8)) + dp(24)), 0);
        std::swprintf(b, sizeof(b) / sizeof(b[0]), L"%.1f", snap.total_mib);
        set_ctrl_text(lbl_conv_summary_, L"会話: " + std::to_wstring(snap.count) + L" 件 | 総容量 " + b +
                                             L" MiB | 接続: OK (HTTP " + std::to_wstring(snap.http_status) + L")");
    }

    void on_conv_delete() {
        const int sel = static_cast<int>(::SendMessageW(lst_conv_, LB_GETCURSEL, 0, 0));
        if (sel < 0 || static_cast<size_t>(sel) >= conv_items_.size()) {
            ::MessageBoxW(hwnd_, L"削除する会話をリストから選択してください。", L"会話セッション削除",
                          MB_OK | MB_ICONINFORMATION);
            return;
        }
        const ConversationItem item = conv_items_[static_cast<size_t>(sel)];
        if (!is_valid_conversation_id(item.id)) {
            ::MessageBoxW(hwnd_, L"不正なセッション ID のため削除できません。", L"会話セッション削除", MB_OK | MB_ICONERROR);
            return;
        }
        wchar_t mib[48];
        std::swprintf(mib, sizeof(mib) / sizeof(mib[0]), L"%.2f", item.mib);
        const std::wstring msg = L"次の会話セッションを削除します。この操作は元に戻せません。\r\n\r\n"
                                 L"セッション ID: " + utf8_to_wide(item.id) + L"\r\n容量: " + mib + L" MiB\r\n\r\n削除しますか？";
        if (::MessageBoxW(hwnd_, msg.c_str(), L"会話セッション削除の確認", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(conv_shared_->mu);
            if (conv_shared_->delete_busy) return;
            conv_shared_->delete_busy = true;
        }
        std::string host;
        int port = 0;
        conv_target(host, port);
        set_ctrl_text(lbl_conv_summary_, L"会話: 削除中... " + utf8_to_wide(item.id));
        std::thread([alive = alive_, shared = conv_shared_, hwnd = hwnd_, host, port, id = item.id]() {
            std::string err;
            int status = 0;
            const bool ok = delete_conversation_local(host, port, id, err, &status, 5000);
            {
                std::lock_guard<std::mutex> lk(shared->mu);
                shared->delete_id = id;
                shared->delete_err = err;
                shared->delete_ok = ok;
                shared->delete_status = status;
                shared->has_delete = true;
                shared->delete_busy = false;
            }
            if (alive->load()) ::PostMessageW(hwnd, WM_APP_CONV_DELETED, 0, 0);
        }).detach();
    }

    void on_conv_deleted() {
        std::string id, err;
        bool ok = false;
        int status = 0;
        {
            std::lock_guard<std::mutex> lk(conv_shared_->mu);
            if (!conv_shared_->has_delete) return;
            id = conv_shared_->delete_id;
            err = conv_shared_->delete_err;
            ok = conv_shared_->delete_ok;
            status = conv_shared_->delete_status;
            conv_shared_->has_delete = false;
        }
        if (ok) {
            append_log_ui(L"[launcher] 会話セッションを削除しました: " + utf8_to_wide(id) + L" (HTTP " + std::to_wstring(status) + L")");
        } else {
            append_log_ui(L"[launcher] ERROR: 会話セッション削除に失敗: " + utf8_to_wide(id) + L" — " + utf8_to_wide(err));
            ::MessageBoxW(hwnd_, (L"会話セッションを削除できませんでした。\r\n" + utf8_to_wide(err)).c_str(),
                          L"会話セッション削除", MB_OK | MB_ICONERROR);
        }
        refresh_conversations();
    }

    // ---------------------------------------------------------------- Model onboarding (Environment tab)
    void start_model_setup() {
        if (mode_ != RunMode::Idle) return;
        refresh_environment(false, false);

        const fs::path script = root_dir_ / L"tools" / L"prepare_model.py";
        std::error_code ec;
        if (!fs::is_regular_file(script, ec)) {
            ::MessageBoxW(hwnd_, (L"tools\\prepare_model.py が見つかりません。\r\n" + script.wstring() +
                                  L"\r\nリリースパッケージを再展開するか、Rootフォルダを確認してください。").c_str(),
                          L"モデル導入不可", MB_OK | MB_ICONWARNING);
            return;
        }
        const bool have_python = fs::is_regular_file(root_dir_ / L".venv" / L"Scripts" / L"python.exe", ec) ||
                                 !env_.python_exe.empty();
        if (!have_python) {
            ::MessageBoxW(hwnd_, L"Python が見つかりません。.venv を作成するか、Python 3 を PATH に追加してから再スキャンしてください。",
                          L"モデル導入不可", MB_OK | MB_ICONWARNING);
            return;
        }

        const auto catalog = get_model_onboarding_catalog();
        const int idx = static_cast<int>(::SendMessageW(cmb_onboard_, CB_GETCURSEL, 0, 0));
        if (idx < 0 || static_cast<size_t>(idx) >= catalog.size()) return;
        const double ram_gib = static_cast<double>(env_.ram.total_phys) / (1024.0 * 1024.0 * 1024.0);
        const std::string model_id = resolve_onboarding_model_id(catalog[static_cast<size_t>(idx)].id, ram_gib);
        const ModelOnboardingSpec* spec = nullptr;
        for (const auto& sp : catalog) {
            if (sp.id == model_id) spec = &sp;
        }
        if (!spec) return;

        const fs::path dest = root_dir_ / L"data" / L"models";
        double free_gib = 0.0;
        const bool have_free = query_free_disk_gib(dest, free_gib);
        wchar_t nb[160];
        if (!have_free) {
            if (::MessageBoxW(hwnd_, L"保存先の空き容量を取得できませんでした。このまま導入を続行しますか？",
                              L"空き容量を確認できません", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) {
                return;
            }
        } else {
            const DiskSpaceCheck chk = evaluate_disk_space_for_model(free_gib, *spec);
            if (!chk.enough_for_download) {
                ::MessageBoxW(hwnd_, (utf8_to_wide(chk.message) + L"\r\n保存先: " + dest.wstring() +
                                      L"\r\n空き容量を確保してから再実行してください。").c_str(),
                              L"空き容量不足 — 導入を開始できません", MB_OK | MB_ICONERROR);
                return;
            }
            if (!chk.enough_for_pack) {
                if (::MessageBoxW(hwnd_, (utf8_to_wide(chk.message) +
                                          L"\r\n\r\nダウンロードは可能ですが、パック展開で容量が不足する可能性があります。\r\n続行しますか？").c_str(),
                                  L"容量逼迫の警告", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) {
                    return;
                }
            }
        }
        {
            std::swprintf(nb, sizeof(nb) / sizeof(nb[0]), L"%.1f GiB（現在の空き容量: %.1f GiB）", spec->download_gib, free_gib);
            std::wstring msg = L"次のモデルを導入します。\r\n\r\nモデル: " + utf8_to_wide(spec->id) +
                               L"\r\n目安ダウンロード量: " + nb + L"\r\n保存先: " + dest.wstring();
            if (spec->preview_only) {
                msg += L"\r\n\r\n※ 事前ダウンロード専用枠です。GGUF とビジョン重みの取得・検証のみ行います（パック変換は行いません）。";
            }
            msg += L"\r\n\r\n中断しても .part が残り、次回再開できます。開始しますか？";
            if (::MessageBoxW(hwnd_, msg.c_str(), L"モデル導入の確認", MB_YESNO | MB_ICONQUESTION) != IDYES) return;
        }

        const std::string cmd = build_prepare_model_command(env_, root_dir_, model_id, false);
        if (cmd.empty()) {
            ::MessageBoxW(hwnd_, L"不正なモデル指定のため導入を開始できません。", L"モデル導入不可", MB_OK | MB_ICONERROR);
            return;
        }
        std::map<std::wstring, std::wstring> env_ov;
        env_ov[L"PYTHONUNBUFFERED"] = L"1";
        env_ov[L"PYTHONIOENCODING"] = L"utf-8";
        std::string err;
        if (!proc_.start(
                utf8_to_wide(cmd), root_dir_.wstring(), env_ov, {},
                [this](const std::wstring& ln) { enqueue_log_from_worker(L"[model] " + ln); },
                [this](DWORD rc) {
                    if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
                },
                &err)) {
            append_log_ui(L"[model] ERROR: 導入プロセス起動失敗: " + utf8_to_wide(err));
            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"起動失敗", MB_OK | MB_ICONERROR);
            return;
        }
        mode_ = RunMode::ModelSetup;
        model_cancel_requested_ = false;
        model_last_logged_bucket_ = -1;
        model_running_id_ = model_id;
        ::SendMessageW(prg_build_, PBM_SETPOS, 0, 0);
        set_ctrl_text(lbl_model_status_, L"導入状況: " + utf8_to_wide(model_id) + L" を開始しました...");
        set_ctrl_text(lbl_status_, L"状態: モデル導入中 (" + utf8_to_wide(model_id) + L")");
        append_log_ui(L"[model] モデル導入開始: " + utf8_to_wide(model_id) + L" (空き " +
                      (have_free ? std::to_wstring(static_cast<int>(free_gib)) + L" GiB" : std::wstring(L"不明")) + L")");
        update_option_enable_state();
    }

    void cancel_model_setup() {
        if (mode_ != RunMode::ModelSetup) return;
        if (::MessageBoxW(hwnd_,
                          L"モデル導入を中断しますか？\r\n\r\nダウンロード済みの分は .part ファイルとして残り、次回の導入時に続きから再開できます。",
                          L"導入の中断", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) {
            return;
        }
        if (mode_ != RunMode::ModelSetup) return;  // finished while the dialog was open
        model_cancel_requested_ = true;
        append_log_ui(L"[model] 中断要求を送信中 (Job Object ごと停止)...");
        proc_.stop(3000);  // exit notification is posted as WM_APP_PROC_EXITED and finalised there
    }

    void on_model_setup_exited(DWORD rc) {
        const std::wstring id = utf8_to_wide(model_running_id_);
        if (model_cancel_requested_) {
            ::SendMessageW(prg_build_, PBM_SETPOS, 0, 0);
            set_ctrl_text(lbl_status_, L"状態: モデル導入を中断しました");
            set_ctrl_text(lbl_model_status_, L"導入状況: 中断しました（.part から再開できます）");
            append_log_ui(L"[model] モデル導入を中断しました: " + id + L" (rc=" + std::to_wstring(rc) + L")");
        } else if (rc == 0) {
            ::SendMessageW(prg_build_, PBM_SETPOS, 100, 0);
            set_ctrl_text(lbl_status_, L"状態: モデル導入完了 (OK)");
            set_ctrl_text(lbl_model_status_, L"導入状況: 完了 (" + id + L")");
            append_log_ui(L"[model] モデル導入が正常終了しました: " + id + L" (exit=0)");
        } else {
            const wchar_t* why = (rc == 2) ? L" — 空き容量不足または未取得ファイルあり" : L"";
            set_ctrl_text(lbl_status_, L"状態: モデル導入失敗 (rc=" + std::to_wstring(rc) + L")");
            set_ctrl_text(lbl_model_status_, L"導入状況: 失敗 (rc=" + std::to_wstring(rc) + L")" + why);
            append_log_ui(L"[model] ERROR: モデル導入に失敗しました: " + id + L" (exit=" + std::to_wstring(rc) + L")" + why);
        }
        model_cancel_requested_ = false;
        refresh_environment(false, true);
        refresh_packs();
    }

    // ---------------------------------------------------------------- Self-calibrated Control Vector (Advanced tab)
    void on_cvec_calib_button() {
        if (mode_ == RunMode::CvecCalibrate) {
            cancel_cvec_calibration();
            return;
        }
        if (mode_ != RunMode::Idle) return;
        const int idx = static_cast<int>(::SendMessageW(cmb_cv_calib_preset_, CB_GETCURSEL, 0, 0));
        std::string preset_id = "over_refusal";
        fs::path custom_pairs;
        if (idx == 1) preset_id = "ja_natural";
        else if (idx == 2) preset_id = "composite";
        else if (idx == 3) {
            preset_id = "custom";
            wchar_t buf[MAX_PATH * 2]{};
            OPENFILENAMEW ofn{};
            ofn.lStructSize = sizeof(ofn);
            ofn.hwndOwner = hwnd_;
            ofn.lpstrFilter = L"Contrast Pairs JSONL (*.jsonl)\0*.jsonl\0All Files (*.*)\0*.*\0";
            ofn.lpstrFile = buf;
            ofn.nMaxFile = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
            ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST;
            if (!::GetOpenFileNameW(&ofn)) return;
            custom_pairs = fs::path(buf);
        }
        start_cvec_calibration(preset_id, custom_pairs, false);
    }

    void start_cvec_calibration(const std::string& preset_raw,
                                const fs::path& custom_pairs_jsonl,
                                bool auto_start_server) {
        if (mode_ != RunMode::Idle) {
            ::MessageBoxW(hwnd_,
                          L"別の処理（サーバー稼働・ビルド・モデル導入など）が実行中のため、Control Vector 生成を開始できません。",
                          L"実行中ロック", MB_OK | MB_ICONWARNING);
            return;
        }
        sync_config_from_ui(true);
        refresh_environment(false, false);

        // Guard against duplicate GPU usage when an external server already listens on target port
        HealthSnapshot existing = poll_server_health(cfg_.host, cfg_.port, 400);
        if (existing.reachable) {
            std::wstring msg = L"ポート :" + std::to_wstring(cfg_.port) +
                               L" で既に別のサーバーが稼働中のため、Control Vector 自動生成を開始できません。\r\n"
                               L"既存サーバーを停止してから再実行してください。";
            append_log_ui(L"[cvec] ERROR: ポート :" + std::to_wstring(cfg_.port) + L" 使用中のため自動生成を拒否しました。");
            ::MessageBoxW(hwnd_, msg.c_str(), L"サーバー稼働中 — 生成不可", MB_OK | MB_ICONWARNING);
            return;
        }

        const std::string preset_id = normalize_cvec_calib_preset(preset_raw);
        std::error_code ec;
        const bool is_mg_calib =
            is_mg_config_hint(cfg_) ||
            classify_model_pack(fs::path(utf8_to_wide(cfg_.pack_dir)), cfg_.native_gguf).kind == ModelPackKind::MuseGlimmer_30B;
        const fs::path script = resolve_cvec_calibrate_script(env_.serve_pythonpath, root_dir_, is_mg_calib);
        if (!fs::is_regular_file(script, ec)) {
            const std::wstring sname = is_mg_calib ? L"tools\\calibrate_mg_cvec.py" : L"tools\\calibrate_cvec.py";
            ::MessageBoxW(hwnd_, (sname + L" が見つかりません。\r\n" + script.wstring()).c_str(),
                          L"生成ツール未検出", MB_OK | MB_ICONWARNING);
            return;
        }
        const fs::path venv_py = root_dir_ / L".venv" / L"Scripts" / L"python.exe";
        fs::path py_exe = fs::is_regular_file(venv_py, ec) ? venv_py : env_.python_exe;
        if (py_exe.empty()) {
            ::MessageBoxW(hwnd_, L"Python が見つかりません。.venv を作成するか Python 3 を PATH に追加してください。",
                          L"Python 未検出", MB_OK | MB_ICONWARNING);
            return;
        }
        const bool has_mg_model =
            is_mg_calib && !cfg_.mg_model_gguf.empty() && fs::is_regular_file(fs::path(utf8_to_wide(cfg_.mg_model_gguf)), ec);
        if (!env_.has_model_pack && !has_mg_model) {
            ::MessageBoxW(hwnd_, L"モデルパックが未検出です。先にモデルを選択・導入してください。",
                          L"モデル未検出", MB_OK | MB_ICONWARNING);
            return;
        }
        const fs::path eng_exe = resolve_engine_exe_for_pack(env_.engine_exe, cfg_, root_dir_);
        if (eng_exe.empty() || !fs::is_regular_file(eng_exe, ec)) {
            ::MessageBoxW(hwnd_, (L"対応する推論エンジンバイナリが見つかりません:\r\n" + eng_exe.wstring()).c_str(),
                          L"エンジン未検出", MB_OK | MB_ICONWARNING);
            return;
        }
        if (preset_id == "custom" && (custom_pairs_jsonl.empty() || !fs::is_regular_file(custom_pairs_jsonl, ec))) {
            ::MessageBoxW(hwnd_, L"カスタム対照ペアファイル (.jsonl) が見つかりません。",
                          L"カスタムペア未検出", MB_OK | MB_ICONWARNING);
            return;
        }

        const fs::path mroot = resolve_models_root(prefs_, root_dir_);
        const fs::path out_gguf = build_cvec_selfcalib_output_path(mroot, root_dir_, cfg_, preset_id);
        fs::create_directories(out_gguf.parent_path(), ec);
        cleanup_cvec_part_file(out_gguf);

        CvecCalibParams params;
        params.python_exe = py_exe;
        params.script_path = script;
        params.engine_exe = eng_exe;
        params.root_dir = root_dir_;
        params.cfg = cfg_;
        params.preset = preset_id;
        params.custom_pairs_jsonl = custom_pairs_jsonl;
        params.output_gguf = out_gguf;
        params.is_igpu_uma = env_.is_igpu_uma;

        const std::vector<std::wstring> argv = build_cvec_calibrate_argv(params);
        const std::wstring cmdline = join_win_cmdline(argv);

        ensure_setvars_env_captured();
        std::map<std::wstring, std::wstring> env_ov;
        env_ov[L"ZES_ENABLE_SYSMAN"] = L"1";
        env_ov[L"SYCL_CACHE_PERSISTENT"] = L"0";
        if (env_.is_igpu_uma) env_ov[L"ARCHI_UMA_L2_MIB"] = L"0";
        env_ov[L"PYTHONUNBUFFERED"] = L"1";
        env_ov[L"PYTHONUTF8"] = L"1";
        env_ov[L"PYTHONIOENCODING"] = L"utf-8";
        if (!env_.serve_pythonpath.empty()) {
            std::wstring cur_pp = get_env_wide(L"PYTHONPATH");
            env_ov[L"PYTHONPATH"] = cur_pp.empty()
                                        ? env_.serve_pythonpath.wstring()
                                        : (env_.serve_pythonpath.wstring() + L";" + cur_pp);
        } else {
            std::wstring cur_pp = get_env_wide(L"PYTHONPATH");
            env_ov[L"PYTHONPATH"] = cur_pp.empty()
                                        ? root_dir_.wstring()
                                        : (root_dir_.wstring() + L";" + cur_pp);
        }
        std::vector<std::wstring> extra_paths;
        if (cached_setvars_env_.empty()) {
            for (const auto& b : collect_oneapi_runtime_bins(env_.oneapi_root)) {
                extra_paths.push_back(b.wstring());
            }
        }

        std::string err;
        const auto* base_env_ptr = cached_setvars_env_.empty() ? nullptr : &cached_setvars_env_;
        if (!proc_.start(
                cmdline, root_dir_.wstring(), env_ov, extra_paths,
                [this](const std::wstring& ln) { enqueue_log_from_worker(L"[cvec] " + ln); },
                [this](DWORD rc) {
                    if (hwnd_) ::PostMessageW(hwnd_, WM_APP_PROC_EXITED, static_cast<WPARAM>(rc), 0);
                },
                &err, base_env_ptr)) {
            cleanup_cvec_part_file(out_gguf);
            append_log_ui(L"[cvec] ERROR: 自己校正プロセス起動失敗: " + utf8_to_wide(err));
            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"起動失敗", MB_OK | MB_ICONERROR);
            return;
        }

        mode_ = RunMode::CvecCalibrate;
        cvec_cancel_requested_ = false;
        cvec_auto_start_after_ = auto_start_server;
        cvec_calib_preset_running_ = preset_id;
        cvec_calib_out_path_ = out_gguf;
        cvec_calib_phase_ = 0;
        cvec_calib_last_pct_ = 0;
        ::SendMessageW(prg_cv_calib_, PBM_SETPOS, 0, 0);
        set_ctrl_text(lbl_cv_calib_status_,
                      L"生成中 (0%): preset=" + utf8_to_wide(preset_id) +
                          (env_.is_igpu_uma ? L" [UMA省メモリ]" : L" [フル品質]"));
        set_ctrl_text(lbl_status_, L"状態: Control Vector 自動生成中 (preset=" + utf8_to_wide(preset_id) + L")");
        append_log_ui(L"[cvec] 自己校正 Control Vector 生成開始: preset=" + utf8_to_wide(preset_id) +
                      L" | engine=" + eng_exe.filename().wstring() +
                      L" | out=" + out_gguf.wstring());
        update_option_enable_state();
    }

    void cancel_cvec_calibration() {
        if (mode_ != RunMode::CvecCalibrate) return;
        if (::MessageBoxW(hwnd_,
                          L"Control Vector の自動生成を中断しますか？\r\n未完了の一時ファイル (.part) は完全に削除されます。",
                          L"生成の中断", MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) {
            return;
        }
        if (mode_ != RunMode::CvecCalibrate) return;
        cvec_cancel_requested_ = true;
        cvec_auto_start_after_ = false;
        append_log_ui(L"[cvec] 中断要求を送信中 (Job Object 配下プロセス終了＋.part 削除)...");
        proc_.stop(3000);
        cleanup_cvec_part_file(cvec_calib_out_path_);
    }

    void on_cvec_calib_exited(DWORD rc) {
        cleanup_cvec_part_file(cvec_calib_out_path_);
        const bool was_cancelled = cvec_cancel_requested_;
        const bool auto_start = cvec_auto_start_after_;
        cvec_cancel_requested_ = false;
        cvec_auto_start_after_ = false;

        if (was_cancelled) {
            ::SendMessageW(prg_cv_calib_, PBM_SETPOS, 0, 0);
            set_ctrl_text(lbl_status_, L"状態: Control Vector 生成を中断しました");
            set_ctrl_text(lbl_cv_calib_status_, L"生成を中断しました（一時ファイル削除済み）");
            append_log_ui(L"[cvec] 生成を中断しました (rc=" + std::to_wstring(rc) + L", .part 削除済み)");
            refresh_environment(false, false);
            return;
        }

        if (rc != 0) {
            ::SendMessageW(prg_cv_calib_, PBM_SETPOS, 0, 0);
            set_ctrl_text(lbl_status_, L"状態: Control Vector 生成失敗 (rc=" + std::to_wstring(rc) + L")");
            set_ctrl_text(lbl_cv_calib_status_, L"生成失敗 (rc=" + std::to_wstring(rc) + L") — ログタブを確認してください");
            append_log_ui(L"[cvec] ERROR: Control Vector 自動生成に失敗しました (rc=" + std::to_wstring(rc) + L")");
            refresh_environment(false, false);
            return;
        }

        ::SendMessageW(prg_cv_calib_, PBM_SETPOS, 100, 0);
        const CvecGgufInspectResult insp = inspect_cvec_gguf_header(cvec_calib_out_path_);
        if (!insp.ok) {
            set_ctrl_text(lbl_status_, L"状態: Control Vector 検証失敗");
            set_ctrl_text(lbl_cv_calib_status_, L"生成 GGUF の検証に失敗しました");
            append_log_ui(L"[cvec] ERROR: 生成 GGUF ヘッダ検証失敗: " + utf8_to_wide(insp.error));
            refresh_environment(false, false);
            return;
        }

        cfg_.cvec_enabled = true;
        cfg_.cvec_path = wide_to_utf8(cvec_calib_out_path_.wstring());
        cfg_.cvec_scale_explicit = false;
        cfg_.cvec_layers_explicit = false;
        sync_cvec_metadata_to_config(cfg_, cvec_calib_out_path_, 0, false);

        const fs::path mroot = resolve_models_root(prefs_, root_dir_);
        const VerifiedCvecPreset after_preset = detect_verified_cvec_preset(cfg_, root_dir_, mroot);
        // If another GGUF (e.g. an existing teacher vector) sorts ahead in models/control_vectors/,
        // bind the newly generated file explicitly without touching or overwriting the existing teacher.
        const bool default_is_generated =
            after_preset.eligible && after_preset.has_default_gguf &&
            _wcsicmp(after_preset.default_gguf_path.lexically_normal().wstring().c_str(),
                     cvec_calib_out_path_.lexically_normal().wstring().c_str()) == 0;
        cfg_.cvec_use_preset = default_is_generated;

        sync_ui_from_config();
        refresh_environment(false, true);

        const std::wstring summary =
            L"生成完了: " + cvec_calib_out_path_.filename().wstring() +
            L" (scale=" + utf8_to_wide(format_double_compact(cfg_.cvec_scale)) +
            L", L" + std::to_wstring(cfg_.cvec_layer_start) + L".." + std::to_wstring(cfg_.cvec_layer_end) + L")" +
            (insp.rank >= 2
                 ? L" | " + utf8_to_wide(format_cvec_rank2_status(cfg_.cvec_scale, cfg_.cvec_layer_start,
                                                                 cfg_.cvec_layer_end, insp.rank, insp.scale2_ratio))
                 : std::wstring());
        set_ctrl_text(lbl_status_, L"状態: Control Vector 生成完了 (OK)");
        set_ctrl_text(lbl_cv_calib_status_, summary);
        append_log_ui(L"[cvec] " + summary);

        if (auto_start) {
            switch_tab(0);
            start_server();
        }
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
            sync_config_from_ui(false);
            if (target_edit == edt_cv_path_) {
                const bool keep_user_scale = cfg_.cvec_scale_explicit || (std::fabs(cfg_.cvec_scale - 1.0) > 1e-6);
                if (sync_cvec_metadata_to_config(cfg_, fs::path(buf), 0, /*respect_explicit=*/keep_user_scale)) {
                    cfg_.cvec_layers_explicit = false;
                    if (!keep_user_scale) {
                        cfg_.cvec_scale_explicit = false;
                        ++ui_programmatic_depth_;
                        set_ctrl_text(edt_cv_scale_, utf8_to_wide(format_double_compact(cfg_.cvec_scale)));
                        --ui_programmatic_depth_;
                    }
                    append_log_ui(L"[cvec] GGUF メタデータを反映: scale=" +
                                  utf8_to_wide(format_double_compact(cfg_.cvec_scale)) +
                                  (keep_user_scale ? L"（入力値を維持）" : L"（推奨値）") +
                                  L", layers=" + std::to_wstring(cfg_.cvec_layer_start) +
                                  L".." + std::to_wstring(cfg_.cvec_layer_end));
                }
            }
            update_cvec_preset_display();
        }
    }

    bool browse_folder_dialog(const wchar_t* title, fs::path& out_dir) {
        BROWSEINFOW bi{};
        bi.hwndOwner = hwnd_;
        bi.lpszTitle = title;
        bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE;
        PIDLIST_ABSOLUTE pidl = ::SHBrowseForFolderW(&bi);
        if (!pidl) return false;
        wchar_t path[MAX_PATH * 2]{};
        bool ok = (::SHGetPathFromIDListW(pidl, path) != FALSE);
        ::CoTaskMemFree(pidl);
        if (ok) out_dir = fs::path(path).lexically_normal();
        return ok;
    }

    void on_change_models_root() {
        fs::path chosen;
        if (!browse_folder_dialog(L"既定のモデル格納ルートフォルダを選択（既定: <AppRoot>\\models）", chosen)) return;
        prefs_.models_root = wide_to_utf8(chosen.wstring());
        std::string err;
        save_launcher_prefs(root_dir_, prefs_, &err);
        set_ctrl_text(edt_models_root_, chosen.wstring());
        append_log_ui(L"[launcher] モデル格納ルート変更・保存: " + chosen.wstring());
        refresh_environment(false, true);
    }

    void on_browse_pack_folder() {
        fs::path chosen;
        if (!browse_folder_dialog(L"単発モデルパックディレクトリを選択（dense.bin / experts.bin を含むフォルダ）", chosen)) return;
        cfg_.pack_dir = wide_to_utf8(chosen.wstring());
        std::vector<std::string> notes;
        const double phys_gib =
            env_.ram.total_phys > 0 ? (static_cast<double>(env_.ram.total_phys) / static_cast<double>(kGiB)) : 0.0;
        const bool uma_compact = prefer_uma_compact_mg(hw_snap_.gpu.is_igpu_uma || env_.is_igpu_uma, phys_gib);
        sync_pack_companions(cfg_, root_dir_, &notes, resolve_models_root(prefs_, root_dir_),
                             M5DefaultAssetPaths{}, MgDefaultAssetPaths{}, uma_compact);
        for (const auto& n : notes) append_log_ui(L"[launcher] モデル連動同期: " + utf8_to_wide(n));
        repopulate_pack_combo();
        refresh_environment(false, true);
    }

    void on_factory_profile_changed() {
        if (!cmb_factory_) return;
        const int idx = static_cast<int>(::SendMessageW(cmb_factory_, CB_GETCURSEL, 0, 0));
        const FactoryProfileKind fk = combo_idx_to_factory_kind(idx);
        if (fk == FactoryProfileKind::Custom) {
            cfg_.factory_profile = FactoryProfileKind::Custom;
            update_hardware_diagnosis(true);
            update_option_enable_state();
            return;
        }
        sync_config_from_ui(false);
        std::vector<std::string> notes;
        const double phys_gib =
            env_.ram.total_phys > 0 ? (static_cast<double>(env_.ram.total_phys) / static_cast<double>(kGiB)) : 0.0;
        const bool uma_compact = prefer_uma_compact_mg(hw_snap_.gpu.is_igpu_uma || env_.is_igpu_uma, phys_gib);
        apply_factory_profile(fk, cfg_, root_dir_, resolve_models_root(prefs_, root_dir_), &notes,
                              Ds4DefaultAssetPaths{}, M5DefaultAssetPaths{}, MgDefaultAssetPaths{}, uma_compact,
                              hw_snap_.gpu.shared_sys_mem_gib);
        // Factory presets are read-only templates: detach from any personal/prod file path until explicitly saved.
        cfg_.config_path.clear();
        sync_ui_from_config();
        refresh_environment(false, true);
        append_log_ui(L"[launcher] 初期プロファイル展開 (上書き保護): " + utf8_to_wide(factory_profile_label_ja(fk)));
        for (const auto& n : notes) {
            append_log_ui(L"[launcher]   " + utf8_to_wide(n));
        }
    }

    void on_personal_profile_selected() {
        const fs::path p = selected_personal_profile_path();
        if (p.empty()) {
            update_option_enable_state();
            return;
        }
        std::string err;
        if (load_config_file(p, cfg_, &err)) {
            sync_ui_from_config();
            refresh_environment(false, true);
            append_log_ui(L"[launcher] 個人プロファイル読込: " + p.filename().wstring());
        } else {
            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"個人プロファイル読込失敗", MB_OK | MB_ICONERROR);
        }
    }

    void on_personal_save_new() {
        sync_config_from_ui(true);
        update_cvec_preset_display();
        const std::string verr = validate_launcher_config(cfg_, cvec_preset_.eligible);
        if (!verr.empty()) {
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
            return;
        }
        const fs::path pdir = personal_profiles_dir(root_dir_);
        std::error_code ec;
        fs::create_directories(pdir, ec);
        wchar_t buf[MAX_PATH * 2] = L"my-profile.json";
        OPENFILENAMEW ofn{};
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = hwnd_;
        ofn.lpstrTitle = L"新規個人プロファイルを保存 (config\\profiles\\<name>.json)";
        ofn.lpstrFilter = L"JSON Profile (*.json)\0*.json\0";
        ofn.lpstrInitialDir = pdir.c_str();
        ofn.lpstrFile = buf;
        ofn.nMaxFile = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
        ofn.lpstrDefExt = L"json";
        ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
        if (!::GetSaveFileNameW(&ofn)) return;

        const fs::path chosen(buf);
        const std::string stem = wide_to_utf8(chosen.stem().wstring());
        fs::path saved_path;
        std::string serr;
        if (!save_personal_profile(root_dir_, stem, cfg_, true, &saved_path, &serr)) {
            ::MessageBoxW(hwnd_, utf8_to_wide(serr).c_str(), L"新規プロファイル保存不可", MB_OK | MB_ICONWARNING);
            return;
        }
        cfg_.config_path = wide_to_utf8(saved_path.wstring());
        refresh_environment(false, false);
        append_log_ui(L"[launcher] 新規個人プロファイルを保存しました: " + saved_path.wstring());
        ::MessageBoxW(hwnd_, (L"個人プロファイルを保存しました:\r\n" + saved_path.wstring()).c_str(),
                      L"保存完了", MB_OK | MB_ICONINFORMATION);
    }

    void on_personal_overwrite() {
        const fs::path target = selected_personal_profile_path();
        if (target.empty() || !is_personal_profile_path(root_dir_, target)) {
            ::MessageBoxW(hwnd_,
                          L"初期プロファイル 5種および本番設定は上書き保護されています。\r\n"
                          L"「新規保存...」で個人プロファイルを作成してください。",
                          L"上書き保護", MB_OK | MB_ICONWARNING);
            return;
        }
        sync_config_from_ui(true);
        update_cvec_preset_display();
        const std::string verr = validate_launcher_config(cfg_, cvec_preset_.eligible);
        if (!verr.empty()) {
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
            return;
        }
        std::string serr;
        if (!overwrite_personal_profile(root_dir_, target, cfg_, &serr)) {
            ::MessageBoxW(hwnd_, utf8_to_wide(serr).c_str(), L"上書き保存失敗", MB_OK | MB_ICONWARNING);
            return;
        }
        cfg_.config_path = wide_to_utf8(target.wstring());
        refresh_environment(false, false);
        append_log_ui(L"[launcher] 個人プロファイルを上書き保存しました: " + target.wstring());
        ::MessageBoxW(hwnd_, (L"個人プロファイルを上書き保存しました:\r\n" + target.filename().wstring()).c_str(),
                      L"上書き保存完了", MB_OK | MB_ICONINFORMATION);
    }

    void on_personal_delete() {
        const fs::path target = selected_personal_profile_path();
        if (target.empty() || !is_personal_profile_path(root_dir_, target)) {
            ::MessageBoxW(hwnd_,
                          L"初期プロファイル 5種および本番設定は削除できません。\r\n"
                          L"削除する個人プロファイルを選択してください。",
                          L"削除不可", MB_OK | MB_ICONWARNING);
            return;
        }
        const std::wstring msg = L"個人プロファイルを削除しますか？\r\n\r\n" + target.wstring();
        if (::MessageBoxW(hwnd_, msg.c_str(), L"個人プロファイル削除の確認",
                          MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2) != IDYES) {
            return;
        }
        std::string serr;
        if (!delete_personal_profile(root_dir_, target, &serr)) {
            ::MessageBoxW(hwnd_, utf8_to_wide(serr).c_str(), L"削除失敗", MB_OK | MB_ICONERROR);
            return;
        }
        if (!cfg_.config_path.empty() &&
            _wcsicmp(fs::path(utf8_to_wide(cfg_.config_path)).lexically_normal().wstring().c_str(),
                     target.lexically_normal().wstring().c_str()) == 0) {
            cfg_.config_path.clear();
        }
        refresh_environment(false, false);
        append_log_ui(L"[launcher] 個人プロファイルを削除しました: " + target.filename().wstring());
    }

    void on_ds4_setup_guide() {
        sync_config_from_ui(false);
        update_hardware_diagnosis(true);
        const Ds4SetupGuideReport rep = evaluate_ds4_setup_guide(cfg_, root_dir_, hw_snap_);
        const std::wstring wrep = utf8_to_wide(rep.full_report_ja);
        append_log_ui(L"[launcher] ArcHitecture-X 4ステップ導入診断: 総合=" +
                      utf8_to_wide(traffic_light_tag_ja(rep.overall)));
        for (const auto& s : rep.steps) {
            append_log_ui(L"[launcher]   Step " + std::to_wstring(s.step_no) + L" " +
                          utf8_to_wide(traffic_light_tag_ja(s.light)) + L" " +
                          utf8_to_wide(s.title_ja) + L": " + utf8_to_wide(s.detail_ja));
        }
        const UINT icon = (rep.overall == TrafficLight::Green)
                              ? MB_ICONINFORMATION
                              : (rep.overall == TrafficLight::Yellow ? MB_ICONWARNING : MB_ICONERROR);
        ::MessageBoxW(hwnd_, wrep.c_str(), L"ArcHitecture-X 4ステップ導入アシスタント", MB_OK | icon);
    }

    void on_save_config(bool save_as) {
        sync_config_from_ui(true);
        update_cvec_preset_display();
        std::string verr = validate_launcher_config(cfg_, cvec_preset_.eligible);
        if (!verr.empty()) {
            ::MessageBoxW(hwnd_, utf8_to_wide(verr).c_str(), L"設定エラー", MB_OK | MB_ICONWARNING);
            return;
        }
        fs::path dst;
        if (save_as) {
            wchar_t buf[MAX_PATH * 2] = L"architec-user.json";
            fs::path init_dir = root_dir_ / L"config";
            OPENFILENAMEW ofn{};
            ofn.lStructSize = sizeof(ofn);
            ofn.hwndOwner = hwnd_;
            ofn.lpstrFilter = L"JSON Config (*.json)\0*.json\0All Files (*.*)\0*.*\0";
            ofn.lpstrInitialDir = init_dir.c_str();
            ofn.lpstrFile = buf;
            ofn.nMaxFile = static_cast<DWORD>(sizeof(buf) / sizeof(buf[0]));
            ofn.lpstrDefExt = L"json";
            ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST;
            if (!::GetSaveFileNameW(&ofn)) return;
            dst = fs::path(buf);
            if (is_protected_factory_or_prod_path(dst)) {
                ::MessageBoxW(hwnd_,
                              L"本番ロールバック保護ファイル (prod-architec-*.json) および初期プロファイル 5種には直接上書きできません。\r\n"
                              L"architec-user.json または config\\profiles\\<name>.json を指定してください。",
                              L"上書き保護", MB_OK | MB_ICONWARNING);
                return;
            }
        } else {
            // Always save user settings safely to config/architec-user.json (or current non-protected user file)
            fs::path cur = cfg_.config_path.empty() ? fs::path{} : fs::path(utf8_to_wide(cfg_.config_path));
            dst = (cur.empty() || is_protected_factory_or_prod_path(cur)) ? default_user_config_path(root_dir_) : cur;
        }

        std::string err;
        if (save_config_file(dst, cfg_, &err)) {
            cfg_.config_path = wide_to_utf8(dst.wstring());
            refresh_environment(false, false);
            append_log_ui(L"[launcher] ユーザー設定を保存しました: " + dst.wstring());
            ::MessageBoxW(hwnd_, (L"設定を保存しました:\r\n" + dst.wstring()).c_str(),
                          L"保存完了", MB_OK | MB_ICONINFORMATION);
        } else {
            ::MessageBoxW(hwnd_, utf8_to_wide(err).c_str(), L"保存失敗", MB_OK | MB_ICONERROR);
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
                mmi->ptMinTrackSize.x = dp(900);
                mmi->ptMinTrackSize.y = dp(700);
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
            case WM_DRAWITEM: {
                draw_owner_button(reinterpret_cast<const DRAWITEMSTRUCT*>(lp));
                return TRUE;
            }
            case WM_CTLCOLORSTATIC: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                HWND ctrl = reinterpret_cast<HWND>(lp);
                bool on_card = (std::find(card_statics_.begin(), card_statics_.end(), ctrl) != card_statics_.end()) ||
                               (std::find(card_checks_.begin(), card_checks_.end(), ctrl) != card_checks_.end());
                if (ctrl == edt_log_) {
                    ::SetTextColor(hdc, theme_.text);
                    ::SetBkColor(hdc, theme_.log_bg);
                    return reinterpret_cast<LRESULT>(theme_.br_log);
                }
                if (ctrl == edt_env_detail_ || ctrl == edt_models_root_) {
                    ::SetTextColor(hdc, theme_.text);
                    ::SetBkColor(hdc, theme_.input_bg);
                    return reinterpret_cast<LRESULT>(theme_.br_input);
                }
                if (ctrl == lbl_hw_banner_) {
                    if (hw_diag_.severity == "critical") {
                        ::SetTextColor(hdc, theme_.crit_text);
                        ::SetBkColor(hdc, theme_.crit_bg);
                        return reinterpret_cast<LRESULT>(theme_.br_crit);
                    }
                    if (hw_diag_.severity == "warning") {
                        ::SetTextColor(hdc, theme_.warn_text);
                        ::SetBkColor(hdc, theme_.warn_bg);
                        return reinterpret_cast<LRESULT>(theme_.br_warn);
                    }
                    ::SetTextColor(hdc, theme_.ok_text);
                    ::SetBkColor(hdc, theme_.card);
                    return reinterpret_cast<LRESULT>(theme_.br_card);
                }
                if (ctrl == lbl_lock_hint_) {
                    ::SetTextColor(hdc, mode_ != RunMode::Idle ? theme_.warn_text : theme_.muted);
                } else if (ctrl == lbl_save_note_ || ctrl == lbl_lg_desc_ || ctrl == lbl_cv_calib_status_ ||
                           ctrl == lbl_metrics_ || ctrl == lbl_kw_count_ || ctrl == lbl_model_status_) {
                    ::SetTextColor(hdc, theme_.muted);
                } else {
                    ::SetTextColor(hdc, theme_.text);
                }
                ::SetBkColor(hdc, on_card ? theme_.card : theme_.bg);
                return reinterpret_cast<LRESULT>(on_card ? theme_.br_card : theme_.br_bg);
            }
            case WM_CTLCOLORBTN: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                HWND ctrl = reinterpret_cast<HWND>(lp);
                bool on_card = (std::find(card_checks_.begin(), card_checks_.end(), ctrl) != card_checks_.end());
                ::SetTextColor(hdc, ::IsWindowEnabled(ctrl) ? theme_.text : theme_.muted);
                ::SetBkColor(hdc, on_card ? theme_.card : theme_.bg);
                return reinterpret_cast<LRESULT>(on_card ? theme_.br_card : theme_.br_bg);
            }
            case WM_CTLCOLOREDIT:
            case WM_CTLCOLORLISTBOX: {
                HDC hdc = reinterpret_cast<HDC>(wp);
                HWND ctrl = reinterpret_cast<HWND>(lp);
                ::SetTextColor(hdc, ::IsWindowEnabled(ctrl) ? theme_.text : theme_.muted);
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
            case WM_APP_HEALTH_UP: {
                if (mode_ != RunMode::ServerRunning) return 0;
                HealthSnapshot s;
                {
                    std::lock_guard<std::mutex> lk(health_mu_);
                    s = latest_health_;
                }
                std::wstring pack_short =
                    utf8_to_wide(format_pack_display_label(fs::path(utf8_to_wide(cfg_.pack_dir)), cfg_.native_gguf));
                if (s.reachable && s.loaded) {
                    set_ctrl_text(lbl_status_,
                                  L"状態: 稼働中 (READY) — http://" +
                                      utf8_to_wide(cfg_.host == "0.0.0.0" ? "127.0.0.1" : cfg_.host) +
                                      L":" + std::to_wstring(cfg_.port));
                    set_ctrl_text(lbl_metrics_,
                                  L"API: OK | " + utf8_to_wide(format_live_metrics_summary(s, wide_to_utf8(pack_short))));
                } else if (s.reachable) {
                    if (active_m5_first_pack_build_) {
                        set_ctrl_text(lbl_status_, L"状態: 初回高速パック生成中 (約150秒 / 2回目以降15〜16秒)...");
                    } else if (active_m5_pack_cache_hit_) {
                        set_ctrl_text(lbl_status_, L"状態: 高速パックロード中 (約15〜16秒)...");
                    } else {
                        set_ctrl_text(lbl_status_, L"状態: モデルロード中 (" + pack_short + L")...");
                    }
                }
                return 0;
            }
            case WM_APP_CONV_LOADED:
                on_conv_loaded();
                return 0;
            case WM_APP_CONV_DELETED:
                on_conv_deleted();
                return 0;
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
                            switch_tab(0);
                            start_server();
                        }
                    } else {
                        set_ctrl_text(lbl_status_, L"状態: ビルド失敗 (rc=" + std::to_wstring(rc) + L")");
                        append_log_ui(L"[build] ERROR: ビルド失敗 (exit=" + std::to_wstring(rc) + L")");
                    }
                } else if (prev == RunMode::ModelSetup) {
                    on_model_setup_exited(rc);
                } else if (prev == RunMode::CvecCalibrate) {
                    on_cvec_calib_exited(rc);
                } else if (prev == RunMode::ServerRunning) {
                    if (active_run_ephemeral_) {
                        set_ctrl_text(edt_log_, L"");
                        active_run_ephemeral_ = false;
                    }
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
                    case IDC_TAB_MAIN: switch_tab(0); break;
                    case IDC_TAB_ADV:  switch_tab(1); break;
                    case IDC_TAB_ENV:  switch_tab(2); break;
                    case IDC_TAB_CONV: switch_tab(3); break;
                    case IDC_BTN_THEME: apply_theme(!theme_.dark); break;

                    case IDC_BTN_START: start_server(); break;
                    case IDC_BTN_STOP:  stop_current(); break;
                    case IDC_BTN_COPY_URL: copy_api_url_to_clipboard(); break;
                    case IDC_BTN_BUILD: start_build(); break;
                    case IDC_BTN_RESCAN:
                        sync_config_from_ui(true);
                        refresh_environment(false, true);
                        break;
                    case IDC_BTN_ADMIN: relaunch_as_admin(); break;
                    case IDC_BTN_MODEL_SETUP:  start_model_setup(); break;
                    case IDC_BTN_MODEL_CANCEL: cancel_model_setup(); break;
                    case IDC_BTN_CONV_REFRESH: refresh_conversations(); break;
                    case IDC_BTN_CONV_DELETE:  on_conv_delete(); break;

                    case IDC_CMB_FACTORY_PROFILE:
                        if (code == CBN_SELCHANGE) on_factory_profile_changed();
                        break;
                    case IDC_BTN_DS4_GUIDE:
                        on_ds4_setup_guide();
                        break;
                    case IDC_CMB_PERSONAL_PROFILE:
                        if (code == CBN_SELCHANGE) on_personal_profile_selected();
                        break;
                    case IDC_BTN_PERSONAL_NEW:
                        on_personal_save_new();
                        break;
                    case IDC_BTN_PERSONAL_OVERWRITE:
                        on_personal_overwrite();
                        break;
                    case IDC_BTN_PERSONAL_DELETE:
                        on_personal_delete();
                        break;
                    case IDC_CMB_DS4_SPEED:
                        if (code == CBN_SELCHANGE) {
                            sync_config_from_ui(false);
                            append_log_ui(L"[launcher] ArcHitecture-X Speed Mode: " +
                                          utf8_to_wide(ds4_speed_mode_label_ja(cfg_.ds4_speed_mode)));
                        }
                        break;
                    case IDC_CMB_M5_PROFILE:
                        if (code == CBN_SELCHANGE) {
                            const int midx = static_cast<int>(::SendMessageW(cmb_m5_profile_, CB_GETCURSEL, 0, 0));
                            const M5BehaviorProfile mp = combo_idx_to_m5_profile(midx);
                            apply_m5_behavior_profile_defaults(cfg_, mp);
                            sync_ui_from_config();
                            append_log_ui(L"[launcher] ArcHitecture-M5 動作モード: " +
                                          utf8_to_wide(m5_behavior_profile_label_ja(mp)));
                        }
                        break;
                    case IDC_CMB_TEMP:
                        if (code == CBN_SELCHANGE || code == CBN_EDITCHANGE) {
                            sync_config_from_ui(false);
                        }
                        break;
                    case IDC_CMB_REASONING:
                        if (code == CBN_SELCHANGE) {
                            sync_config_from_ui(false);
                        }
                        break;
                    case IDC_CMB_CTX:
                        if (code == CBN_SELCHANGE || code == CBN_EDITCHANGE) {
                            sync_config_from_ui(false);
                            update_hardware_diagnosis(false);
                        }
                        break;
                    case IDC_CMB_PACK:
                        if (code == CBN_SELCHANGE) {
                            sync_config_from_ui(true);
                            refresh_environment(false, true);
                        }
                        break;
                    case IDC_CMB_MEM_PROFILE:
                        if (code == CBN_SELCHANGE) on_memory_profile_changed();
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
                    case IDC_BTN_MODELS_DIR:  on_change_models_root(); break;
                    case IDC_BTN_BROWSE_PACK: on_browse_pack_folder(); break;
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
                    case IDC_BTN_SAVE_USER: on_save_config(false); break;
                    case IDC_BTN_SAVE_AS:   on_save_config(true); break;
                    case IDC_BTN_BROWSE_CV:
                        on_browse_file(edt_cv_path_, L"GGUF Control Vector (*.gguf)\0*.gguf\0All Files (*.*)\0*.*\0");
                        break;
                    case IDC_BTN_CV_CALIB:
                        on_cvec_calib_button();
                        break;
                    case IDC_BTN_BROWSE_LOOP:
                        on_browse_file(edt_loop_adapter_, L"Loop sidecar (*.safetensors)\0*.safetensors\0All Files (*.*)\0*.*\0");
                        sync_config_from_ui(false);
                        break;
                    case IDC_CHK_LOOP_EN:
                        sync_config_from_ui(false);
                        if (cfg_.loop_adapter.empty() && env_.has_loop_adapter &&
                            ::SendMessageW(chk_loop_en_, BM_GETCHECK, 0, 0) == BST_CHECKED) {
                            set_ctrl_text(edt_loop_adapter_, utf8_to_wide(env_.loop_adapter_path));
                            sync_config_from_ui(false);
                        }
                        update_option_enable_state();
                        break;
                    case IDC_CMB_LOOP_MODE:
                        if (code == CBN_SELCHANGE) sync_config_from_ui(false);
                        break;
                    case IDC_CMB_LG_MODE:
                        if (code == CBN_SELCHANGE) {
                            sync_config_from_ui(false);
                            update_cvec_preset_display();
                        }
                        break;
                    case IDC_CHK_LG_EN:
                        sync_config_from_ui(false);
                        update_cvec_preset_display();
                        break;
                    case IDC_CHK_CV_EN:
                        sync_config_from_ui(false);
                        update_cvec_preset_display();
                        update_option_enable_state();
                        break;
                    case IDC_CHK_CV_PRESET:
                        sync_config_from_ui(false);
                        // When switching from simple preset to custom mode, auto-prefill default GGUF path if empty
                        // while preserving any scale explicitly typed by the user.
                        if (!cfg_.cvec_use_preset && cfg_.cvec_path.empty() &&
                            cvec_preset_.eligible && cvec_preset_.has_default_gguf) {
                            cfg_.cvec_path = wide_to_utf8(cvec_preset_.default_gguf_path.wstring());
                            ++ui_programmatic_depth_;
                            set_ctrl_text(edt_cv_path_, cvec_preset_.default_gguf_path.wstring());
                            if (!cfg_.cvec_scale_explicit && cvec_preset_.has_recommended_scale &&
                                std::fabs(cfg_.cvec_scale - 1.0) <= 1e-6) {
                                cfg_.cvec_scale = cvec_preset_.scale;
                                set_ctrl_text(edt_cv_scale_, utf8_to_wide(format_double_compact(cfg_.cvec_scale)));
                            }
                            --ui_programmatic_depth_;
                        }
                        update_cvec_preset_display();
                        update_option_enable_state();
                        break;
                    case IDC_EDT_CV_SCALE:
                        if (code == EN_CHANGE && ui_programmatic_depth_ == 0) {
                            try {
                                const double v = std::stod(wide_to_utf8(get_ctrl_text(edt_cv_scale_)));
                                if (std::isfinite(v)) {
                                    cfg_.cvec_scale = v;
                                    cfg_.cvec_scale_explicit = true;
                                }
                            } catch (...) {}
                            if (lbl_cv_model_info_) apply_cvec_info_label();
                        }
                        break;
                    case IDC_CHK_FILTER_KW: rerender_log_view(); break;
                    case IDC_BTN_SAVE_LOG:  on_save_log(); break;
                    case IDC_BTN_CLEAR_LOG:
                        log_buf_.clear();
                        set_ctrl_text(edt_log_, L"");
                        set_ctrl_text(lbl_kw_count_, L"除外: 0 行");
                        break;
                }
                return 0;
            }
            case WM_CLOSE:
                if (mode_ != RunMode::Idle) {
                    stop_current();
                }
                ::DestroyWindow(hwnd_);
                return 0;
            case WM_DESTROY:
                alive_->store(false);
                ::PostQuitMessage(0);
                return 0;
            default:
                return ::DefWindowProcW(hwnd_, msg, wp, lp);
        }
    }
};

}  // namespace archi::launcher::ui

#endif  // _WIN32
