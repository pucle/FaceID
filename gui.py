#!/usr/bin/env python
"""Club Face ID - giao diện đồ hoạ (thay cho terminal).

    python gui.py          (Windows: bấm đúp scripts\\start_gui.bat)

Dùng lại đúng pipeline của manage.py / enrollment.py / attendance_service.py:
cùng cơ sở dữ liệu data/faceid.db, cùng luật nhận/loại ảnh, cùng ngưỡng nhận diện.
Không cần thư viện mới (Tkinter đi kèm Python; Linux: sudo apt install python3-tk).
"""
import sys

try:
    import tkinter as tk
    from tkinter import messagebox
except ImportError:                                           # pragma: no cover
    sys.exit("Thiếu Tkinter. Linux: sudo apt install python3-tk  (Windows: cài lại Python và tick 'tcl/tk').")

try:
    import cv2
    import numpy as np
    import onnxruntime  # noqa: F401
except ImportError as _e:                                     # pragma: no cover
    _r = tk.Tk(); _r.withdraw()
    messagebox.showerror("Thiếu thư viện", f"{_e}\n\nChạy: pip install -r requirements.txt")
    sys.exit(1)

import base64
import contextlib
import csv
import io
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import traceback
import zipfile
from pathlib import Path
from tkinter import filedialog, ttk
import tkinter.font as tkfont
from types import SimpleNamespace as NS

from common import HERE, data_dir, load_config, load_engine, read_image, save_config, strip_accents
from enrollment import POSES, capture_frames, enroll_images, list_images, make_aug_embeddings, parse_label
from face_id_runtime import FaceTracker, UNKNOWN, quality_gate
from facestore import FaceStore
import manage as mg

APP_TITLE = "Club Face ID"
BAN_CHOICES = ["", "CM", "TC", "SK", "TT"]
WEAK_N = 8                                                    # như `manage.py list --weak 8`
IMG_TYPES = [("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp *.jfif *.tif *.tiff"), ("Tất cả", "*.*")]
C = dict(bg="#f3f5f8", card="#ffffff", ink="#1f2937", mute="#6b7280", line="#d9dee6",
         accent="#2563eb", accent_d="#1d4ed8", ok="#15803d", warn="#b45309", bad="#b91c1c", dark="#111827")

REASONS = [
    ("no_face", "Không thấy khuôn mặt"),
    ("face_too_small", "Mặt quá nhỏ — chụp gần hơn hoặc dùng ảnh lớn hơn"),
    ("low_det_score", "Mặt không rõ ràng"),
    ("multiple_faces", "Có nhiều người trong ảnh"),
    ("blurry", "Ảnh bị mờ"),
    ("trung_anh", "Trùng với ảnh đã có"),
    ("khong_khop_voi_cac_anh_khac", "Không khớp với các ảnh khác của người này — có thể sai người"),
    ("giong_thanh_vien_khac", "Giống một thành viên khác — trùng người hoặc gắn nhầm MSSV"),
    ("khong_doc_duoc_anh", "Không đọc được file ảnh"),
    ("ten_thu_muc_khong_co_MSSV", "Tên thư mục không có MSSV"),
    ("chua_co_thanh_vien_va_thieu_ten", "Chưa có thành viên và thiếu họ tên"),
]
SKIP_VI = {"no_face": "Không thấy khuôn mặt", "too_small": "Mặt quá nhỏ — lại gần hơn", "low_det_score": "Mặt chưa rõ",
           "blurry": "Ảnh mờ", "head_turned": "Mặt quay quá nhiều", "head_tilted": "Đầu ngửa/cúi quá nhiều"}


# ----------------------------------------------------------------------------- helpers
def vi_reason(code):
    code = str(code)
    for k, v in REASONS:
        if code.startswith(k):
            m = re.search(r"\(([^)]*)\)", code)
            if k in ("face_too_small", "low_det_score") and m:
                return f"{v} ({m.group(1)})"
            if k == "giong_thanh_vien_khac" and m:
                return f"{v} ({m.group(1).split()[0]})"
            return v
    return code


def vi_warning(w, mid=""):
    m = re.search(r"moi co (\d+) anh that", str(w))
    if m:
        return f"{mid} mới có {m.group(1)} ảnh thật — nên có từ {WEAK_N} ảnh (thẳng, ±45°, ngửa, cúi) để nhận diện ổn định."
    return str(w)


def friendly(exc):
    s = str(exc)
    if "Thieu model" in s:
        return "Chưa có file model nhận diện. Vào tab Bảo trì → \"Tải model\" (cần Internet) hoặc chép 2 file .onnx vào thư mục models/."
    if isinstance(exc, KeyError) and exc.args:
        return str(exc.args[0])
    return s or exc.__class__.__name__


def log_error(text):
    try:
        cfg = load_config()
        with open(data_dir(cfg) / "gui.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}\n")
    except Exception:
        pass


def fit(img, mw, mh):
    h, w = img.shape[:2]
    s = min(mw / w, mh / h)
    if abs(s - 1) < 0.01:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def to_photo(bgr):
    ok, buf = cv2.imencode(".png", bgr)
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()))


def member_label(m):
    return f"{m['member_id']} – {m['name']}"


def open_path(p):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(p))                                   # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception as e:
        messagebox.showerror("Không mở được", str(e))


def safe_extract(zpath, dest):
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if dest not in target.parents and target != dest:
                raise ValueError(f"File zip không an toàn: {info.filename}")
        zf.extractall(dest)


def find_dataset_root(tmp):
    tmp = Path(tmp)
    for cand in (tmp / "dataset", tmp):
        if (cand / "manifest.csv").exists():
            return cand
    if (tmp / "dataset").is_dir():
        return tmp / "dataset"
    subs = [p for p in tmp.iterdir() if p.is_dir()]
    files = [p for p in tmp.iterdir() if p.is_file()]
    return subs[0] if len(subs) == 1 and not files else tmp


def read_manifest(root):
    p = Path(root) / "manifest.csv"
    out = {}
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            mid = (r.get("member_id") or "").strip()
            if mid:
                out[mid] = ((r.get("full_name") or "").strip(), (r.get("group") or "").strip())
    return out


def regen_aug(st, eng, cfg, mid):
    """Sinh lại bản giả lập webcam từ các ảnh thật còn lại (giống `reembed`). False nếu thiếu ảnh gốc nên giữ nguyên."""
    rows = st.samples(mid, kinds=["real", "auto"], enabled_only=True, with_emb=False)
    crops = []
    for s in rows:
        p = st.crops_dir / s["crop_path"] if s["crop_path"] else None
        img = read_image(p, 0) if p is not None and p.exists() else None
        if img is None:
            return False
        crops.append((s, img))
    st.delete_samples(mid, ["aug"])
    rng = np.random.RandomState(0)
    for s, img in crops:
        for e in make_aug_embeddings(eng, img, cfg["enroll"]["aug_per_sample"], rng):
            st.add_sample(mid, e, "aug", f"aug:{s['source']}"[:200], s["pose"], {}, None)
    return True


class LogWriter(io.TextIOBase):
    """Chuyển print() của manage.py vào khung log (an toàn giữa các luồng)."""

    def __init__(self, emit):
        super().__init__()
        self.emit = emit

    def write(self, s):
        if s:
            self.emit(s)
        return len(s or "")

    def flush(self):
        pass


# ----------------------------------------------------------------------------- backend
class Backend:
    """Cấu hình + engine dùng chung. Mỗi luồng tự mở FaceStore riêng (sqlite không dùng chéo luồng)."""

    def __init__(self):
        self.cfg = load_config()
        self._eng, self._shas = None, None
        self._lock = threading.Lock()

    def reload_cfg(self):
        self.cfg = load_config()

    def new_store(self):
        d = data_dir(self.cfg)
        return FaceStore(d / "faceid.db", d / "crops")

    def engine(self, store=None):
        with self._lock:
            if self._eng is None:
                self._eng, self._shas = load_engine(self.cfg)
            eng, shas = self._eng, self._shas
        st = store or self.new_store()
        try:
            ok, msg = st.check_models(shas)
        finally:
            if store is None:
                st.close()
        if not ok:
            raise RuntimeError(msg)
        return eng

    def reset_engine(self):
        with self._lock:
            self._eng = None

    def provider_text(self):
        try:
            return self._eng.active_providers["detector"][0].replace("ExecutionProvider", "")
        except Exception:
            return "?"


class Camera:
    """Đọc camera liên tục ở luồng riêng; nơi khác chỉ lấy khung mới nhất."""

    def __init__(self, index, cam_cfg):
        from attendance_service import FrameSource
        self.src = FrameSource(index, cam_cfg)
        self.latest, self.err, self._stop = None, None, False
        self._lock = threading.Lock()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        fails = 0
        while not self._stop:
            ok, fr = self.src.read()
            if ok:
                fails = 0
                with self._lock:
                    self.latest = fr
            else:
                fails += 1
                if fails > 100:
                    self.err = "Camera ngừng trả khung hình (rút cáp? ứng dụng khác đang dùng camera?)"
                    return
                time.sleep(0.05)

    def frame(self):
        with self._lock:
            return self.latest

    def close(self):
        self._stop = True
        self.th.join(2)
        try:
            self.src.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------- dialogs
class Dialog(tk.Toplevel):
    def __init__(self, parent, title, w=None, h=None):
        super().__init__(parent)
        self.title(title)
        self.configure(bg=C["bg"])
        self.transient(parent.winfo_toplevel())
        self.resizable(False, False) if not (w and h) else None
        self.bind("<Escape>", lambda e: self.destroy())
        self._geom = (w, h)
        self.after(10, self._place)

    def _place(self):
        self.update_idletasks()
        w, h = self._geom if all(self._geom) else (self.winfo_reqwidth(), self.winfo_reqheight())
        p = self.master.winfo_toplevel()
        x = p.winfo_rootx() + max(0, (p.winfo_width() - w) // 2)
        y = p.winfo_rooty() + max(0, (p.winfo_height() - h) // 3)
        self.geometry(f"{w}x{h}+{x}+{y}")
        try:
            self.grab_set()
        except tk.TclError:
            pass


def ask_confirm(parent, title, message, yes="Đồng ý", check=None, danger=False):
    res = {"ok": False, "chk": False}
    d = Dialog(parent, title)
    body = ttk.Frame(d, padding=18)
    body.pack(fill="both")
    ttk.Label(body, text=message, wraplength=420, justify="left").pack(anchor="w")
    var = tk.BooleanVar(value=False)
    if check:
        ttk.Checkbutton(body, text=check, variable=var).pack(anchor="w", pady=(12, 0))
    bar = ttk.Frame(body)
    bar.pack(fill="x", pady=(16, 0))

    def go(ok):
        res["ok"], res["chk"] = ok, var.get()
        d.destroy()
    ttk.Button(bar, text=yes, style="Danger.TButton" if danger else "Accent.TButton", command=lambda: go(True)).pack(side="right")
    ttk.Button(bar, text="Huỷ", command=lambda: go(False)).pack(side="right", padx=8)
    d.wait_window()
    return res["ok"], res["chk"]


class MemberDialog(Dialog):
    def __init__(self, app, member=None, on_saved=None):
        super().__init__(app, "Thêm thành viên" if member is None else "Sửa thành viên")
        self.app, self.member, self.on_saved = app, member, on_saved
        f = ttk.Frame(self, padding=18)
        f.pack(fill="both")
        self.v = {k: tk.StringVar() for k in ("id", "name", "ban", "status", "note")}
        if member:
            self.v["id"].set(member["member_id"]); self.v["name"].set(member["name"] or "")
            self.v["ban"].set(member["ban"] or ""); self.v["note"].set(member["note"] or "")
            self.v["status"].set("Hoạt động" if member["status"] == "active" else "Đã nghỉ")
        rows = [("MSSV *", ttk.Entry(f, textvariable=self.v["id"], width=34)),
                ("Họ tên *", ttk.Entry(f, textvariable=self.v["name"], width=34)),
                ("Ban", ttk.Combobox(f, textvariable=self.v["ban"], values=BAN_CHOICES, width=10)),
                ("Ghi chú", ttk.Entry(f, textvariable=self.v["note"], width=34))]
        if member:
            rows.insert(3, ("Trạng thái", ttk.Combobox(f, textvariable=self.v["status"], values=["Hoạt động", "Đã nghỉ"], state="readonly", width=14)))
        for i, (lab, w) in enumerate(rows):
            ttk.Label(f, text=lab).grid(row=i, column=0, sticky="w", pady=5, padx=(0, 12))
            w.grid(row=i, column=1, sticky="w", pady=5)
        hint = ("Đổi MSSV: ảnh mẫu và lịch sử điểm danh đi theo. Đổi sang \"Đã nghỉ\": khỏi danh sách nhận diện nhưng giữ dữ liệu."
                if member else "MSSV là khoá của thành viên (8–10 chữ số). Sau khi lưu có thể đăng ký mặt ngay.")
        ttk.Label(f, text=hint, style="Mute.TLabel", wraplength=380, justify="left").grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(8, 0))
        bar = ttk.Frame(f)
        bar.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="e", pady=(14, 0))
        ttk.Button(bar, text="Huỷ", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(bar, text="Lưu", style="Accent.TButton", command=self.save).pack(side="right")
        self.bind("<Return>", lambda e: self.save())

    def save(self):
        mid, name = self.v["id"].get().strip(), self.v["name"].get().strip()
        ban, note = self.v["ban"].get().strip().upper() or None, self.v["note"].get().strip() or None
        if not mid or not name:
            messagebox.showwarning("Thiếu thông tin", "Cần nhập MSSV và họ tên.", parent=self)
            return
        if not re.fullmatch(r"\d{8,10}", mid) and not messagebox.askyesno("MSSV lạ", f"MSSV \"{mid}\" không phải 8–10 chữ số. Vẫn lưu?", parent=self):
            return
        st = self.app.ms
        try:
            if self.member is None:
                st.add_member(mid, name, ban, note=note)
            else:
                old = self.member["member_id"]
                st.update_member(old, name=name, ban=ban, note=note, status="active" if self.v["status"].get() == "Hoạt động" else "inactive")
                if mid != old:
                    st.rename_member_id(old, mid)
        except (ValueError, KeyError) as e:
            messagebox.showerror("Không lưu được", friendly(e), parent=self)
            return
        self.destroy()
        self.app.refresh_all()
        self.app.toast(("Đã thêm " if self.member is None else "Đã cập nhật ") + f"{mid} – {name}. Service tự nạp lại trong vài giây.")
        if self.on_saved:
            self.on_saved(mid)


class ReportWindow(Dialog):
    def __init__(self, app, reports, title="Kết quả", dry=False, header=""):
        super().__init__(app, title, 820, 520)
        self.resizable(True, True)
        acc = sum(len(r["accepted"]) for r in reports)
        rej = sum(len(r["rejected"]) for r in reports)
        top = ttk.Frame(self, padding=(16, 14, 16, 4))
        top.pack(fill="x")
        ttk.Label(top, text=f"Nhận {acc} ảnh · Loại {rej} ảnh" + ("   (CHẠY THỬ — chưa lưu gì)" if dry else ""), style="H2.TLabel").pack(anchor="w")
        if header:
            ttk.Label(top, text=header, style="Mute.TLabel", wraplength=780, justify="left").pack(anchor="w", pady=(4, 0))
        cols = ("res", "member", "file", "why")
        tree = ttk.Treeview(self, columns=cols, show="headings", selectmode="browse")
        for c, t, w in (("res", "Kết quả", 80), ("member", "Thành viên", 100), ("file", "Ảnh", 170), ("why", "Chi tiết", 420)):
            tree.heading(c, text=t); tree.column(c, width=w, anchor="w")
        tree.tag_configure("ok", foreground=C["ok"]); tree.tag_configure("bad", foreground=C["bad"])
        sb = ttk.Scrollbar(self, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="top", fill="both", expand=True, padx=(16, 0), pady=6)
        sb.place(in_=tree, relx=1.0, rely=0, relheight=1.0, anchor="ne")
        warns = []
        for r in reports:
            for n, d in r["accepted"]:
                m = re.search(r"side=(\d+)px", d)
                tree.insert("", "end", values=("✓ Nhận", r["member_id"], n, f"mặt {m.group(1)}px" if m else d), tags=("ok",))
            for n, why in r["rejected"]:
                tree.insert("", "end", values=("✗ Loại", r["member_id"], n, vi_reason(why)), tags=("bad",))
            warns += [vi_warning(w, r["member_id"]) for w in r["warnings"]]
        if warns:
            ttk.Label(self, text="\n".join(warns), foreground=C["warn"], wraplength=780, justify="left", padding=(16, 0)).pack(anchor="w")
        bar = ttk.Frame(self, padding=14)
        bar.pack(fill="x")
        ttk.Button(bar, text="Đóng", style="Accent.TButton", command=self.destroy).pack(side="right")


class SamplesDialog(Dialog):
    COLS = 6

    def __init__(self, app, mid):
        super().__init__(app, f"Ảnh mẫu – {mid}", 880, 640)
        self.resizable(True, True)
        self.app, self.mid, self.checks, self.imgs = app, mid, {}, []
        self.info = ttk.Label(self, style="Mute.TLabel", padding=(16, 12, 16, 0))
        self.info.pack(anchor="w")
        bar = ttk.Frame(self, padding=(16, 8))
        bar.pack(fill="x")
        for t, fn, st in (("Chọn tất cả", lambda: self.set_all(True), None), ("Bỏ chọn", lambda: self.set_all(False), None),
                          ("Tắt / bật ảnh đã chọn", self.toggle, None), ("Xoá ảnh đã chọn", self.delete_sel, "Danger.TButton"),
                          ("Xoá toàn bộ mặt của người này", self.delete_all, "Danger.TButton")):
            ttk.Button(bar, text=t, command=fn, **({"style": st} if st else {})).pack(side="left", padx=(0, 6))
        wrap = ttk.Frame(self)
        wrap.pack(fill="both", expand=True, padx=(16, 0), pady=(0, 12))
        self.cv = tk.Canvas(wrap, bg=C["card"], highlightthickness=0)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.cv.yview)
        self.cv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y"); self.cv.pack(side="left", fill="both", expand=True)
        self.grid_f = tk.Frame(self.cv, bg=C["card"])
        self.cv.create_window((0, 0), window=self.grid_f, anchor="nw")
        self.grid_f.bind("<Configure>", lambda e: self.cv.configure(scrollregion=self.cv.bbox("all")))
        self.cv.bind_all("<MouseWheel>", lambda e: self.cv.yview_scroll(int(-e.delta / 120), "units"))
        self.bind("<Destroy>", lambda e: self.cv.unbind_all("<MouseWheel>") if e.widget is self else None)
        self.load()

    def load(self):
        for w in self.grid_f.winfo_children():
            w.destroy()
        self.checks, self.imgs = {}, []
        st = self.app.ms
        rows = st.samples(self.mid, kinds=["real", "auto"], enabled_only=False, with_emb=False)
        n_aug = len(st.samples(self.mid, kinds=["aug"], enabled_only=False, with_emb=False))
        self.info.configure(text=f"{len(rows)} ảnh thật · {n_aug} bản giả lập webcam (sinh tự động từ ảnh thật, không có ảnh để xem). "
                                 "Click vào ảnh để chọn; ảnh sai người / mờ / che mặt nên xoá.")
        for i, s in enumerate(rows):
            p = st.crops_dir / s["crop_path"] if s["crop_path"] else None
            img = read_image(p, 0) if p is not None and p.exists() else None
            cell = tk.Frame(self.grid_f, bg=C["card"], padx=6, pady=6)
            cell.grid(row=i // self.COLS, column=i % self.COLS)
            var = tk.BooleanVar(value=False)
            self.checks[s["sample_id"]] = (var, s)
            if img is not None:
                ph = to_photo(cv2.resize(img, (120, 120)))
                self.imgs.append(ph)
                lab = tk.Label(cell, image=ph, bd=2, relief="flat")
            else:
                lab = tk.Label(cell, text="(không có ảnh)", width=14, height=7, bg="#e5e7eb")
            lab.pack()
            off = "" if s["enabled"] else " · TẮT"
            ttk.Checkbutton(cell, variable=var, text=f"#{s['sample_id']} {s['pose'] or ''} {s['det_score'] or 0:.2f}{off}").pack()
            lab.bind("<Button-1>", lambda e, v=var: v.set(not v.get()))
        if not rows:
            ttk.Label(self.grid_f, text="Thành viên này chưa có ảnh thật nào.", padding=20).grid()

    def selected(self):
        return [sid for sid, (v, _) in self.checks.items() if v.get()]

    def set_all(self, val):
        for v, _ in self.checks.values():
            v.set(val)

    def _apply(self, job, msg):
        def work():
            st = self.app.be.new_store()
            try:
                eng = self.app.be.engine(st)
                return job(st, eng)
            finally:
                st.close()

        def done(ok_regen):
            self.app.refresh_all()
            if self.winfo_exists():
                self.load()
            self.app.toast(msg + ("" if ok_regen is not False else " (bản giả lập giữ nguyên vì thiếu ảnh gốc)"))
        self.app.run_task(work, done, busy="Đang cập nhật mẫu…")

    def toggle(self):
        ids = self.selected()
        if not ids:
            return messagebox.showinfo("Chưa chọn ảnh", "Hãy click chọn ít nhất một ảnh.", parent=self)

        def job(st, eng):
            had = bool(st.samples(self.mid, kinds=["aug"], enabled_only=False, with_emb=False))
            for sid in ids:
                _, s = self.checks[sid]
                st.set_sample_enabled(sid, not s["enabled"])
            return regen_aug(st, eng, self.app.be.cfg, self.mid) if had else True
        self._apply(job, f"Đã đổi trạng thái {len(ids)} ảnh.")

    def delete_sel(self):
        ids = self.selected()
        if not ids:
            return messagebox.showinfo("Chưa chọn ảnh", "Hãy click chọn ít nhất một ảnh.", parent=self)
        ok, _ = ask_confirm(self, "Xoá ảnh", f"Xoá {len(ids)} ảnh đã chọn? Bản giả lập sẽ được sinh lại từ các ảnh còn lại.", "Xoá", danger=True)
        if not ok:
            return

        def job(st, eng):
            had = bool(st.samples(self.mid, kinds=["aug"], enabled_only=False, with_emb=False))
            st.delete_samples(self.mid, sample_ids=ids)
            return regen_aug(st, eng, self.app.be.cfg, self.mid) if had else True
        self._apply(job, f"Đã xoá {len(ids)} ảnh.")

    def delete_all(self):
        ok, _ = ask_confirm(self, "Xoá toàn bộ mặt", f"Xoá TOÀN BỘ dữ liệu khuôn mặt của {self.mid}? Thành viên vẫn còn trong danh sách nhưng sẽ không được nhận diện cho đến khi đăng ký lại.", "Xoá hết", danger=True)
        if ok:
            n = self.app.ms.delete_samples(self.mid)
            self.app.refresh_all(); self.load(); self.app.toast(f"Đã xoá {n} mẫu của {self.mid}.")


# ----------------------------------------------------------------------------- tabs
class Tab(ttk.Frame):
    key, title = "", ""

    def on_show(self):
        pass

    def on_hide(self):
        pass

    def refresh(self):
        pass


class MembersTab(Tab):
    key, title = "members", "Thành viên"
    COLS = (("id", "MSSV", 110, "w"), ("name", "Họ tên", 280, "w"), ("ban", "Ban", 60, "center"),
            ("status", "Trạng thái", 100, "center"), ("faces", "Ảnh thật", 80, "e"), ("aug", "Giả lập", 80, "e"))
    FILTERS = ["Tất cả", "Đang hoạt động", "Đã nghỉ", "Chưa có mặt", f"Ít ảnh (<{WEAK_N})"]

    def __init__(self, app):
        super().__init__(app.nb, padding=14)
        self.app, self.sort = app, ("id", False)
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Tìm:").pack(side="left")
        self.q = tk.StringVar()
        self.q.trace_add("write", lambda *a: self.refresh())
        ttk.Entry(top, textvariable=self.q, width=30).pack(side="left", padx=(6, 14))
        self.flt = tk.StringVar(value=self.FILTERS[0])
        cb = ttk.Combobox(top, textvariable=self.flt, values=self.FILTERS, state="readonly", width=18)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self.count = ttk.Label(top, style="Mute.TLabel")
        self.count.pack(side="right")
        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, pady=10)
        self.tree = ttk.Treeview(mid, columns=[c[0] for c in self.COLS], show="headings", selectmode="browse")
        for c, t, w, a in self.COLS:
            self.tree.heading(c, text=t, command=lambda c=c: self.sort_by(c))
            self.tree.column(c, width=w, anchor=a)
        self.tree.tag_configure("noface", foreground=C["bad"])
        self.tree.tag_configure("weak", foreground=C["warn"])
        self.tree.tag_configure("off", foreground=C["mute"])
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", lambda e: self.edit())
        self.tree.bind("<Button-3>", self.popup)
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        for t, fn, st in (("+ Thêm thành viên", self.add, "Accent.TButton"), ("Sửa thông tin", self.edit, None),
                          ("Đăng ký mặt (webcam)", self.capture, None), ("Thêm ảnh từ file", self.photos, None),
                          ("Xem / xoá ảnh mẫu", self.samples, None), ("Xoá thành viên", self.delete, "Danger.TButton")):
            ttk.Button(bar, text=t, command=fn, **({"style": st} if st else {})).pack(side="left", padx=(0, 6))
        ttk.Label(self, text="Đỏ = chưa có dữ liệu mặt (không được nhận diện) · Cam = ít ảnh, nên bổ sung · Xám = đã nghỉ. Nháy đúp một dòng để sửa.",
                  style="Mute.TLabel").pack(anchor="w", pady=(8, 0))
        self.menu = tk.Menu(self, tearoff=0)
        for t, fn in (("Sửa thông tin", self.edit), ("Đăng ký mặt (webcam)", self.capture), ("Thêm ảnh từ file", self.photos),
                      ("Xem / xoá ảnh mẫu", self.samples), ("Xoá thành viên", self.delete)):
            self.menu.add_command(label=t, command=fn)

    def popup(self, e):
        iid = self.tree.identify_row(e.y)
        if iid:
            self.tree.selection_set(iid)
            self.menu.tk_popup(e.x_root, e.y_root)

    def sort_by(self, col):
        self.sort = (col, not self.sort[1] if self.sort[0] == col else False)
        self.refresh()

    def sel(self):
        s = self.tree.selection()
        if not s:
            messagebox.showinfo("Chưa chọn", "Hãy chọn một thành viên trong danh sách.")
            return None
        return s[0]

    def refresh(self):
        rows = self.app.ms.list_members()
        n_all, n_noface = len(rows), sum(1 for r in rows if r["status"] == "active" and r["n_real"] + r["n_auto"] == 0)
        qs, f = strip_accents(self.q.get()).lower().strip(), self.flt.get()
        keep = []
        for r in rows:
            nf = r["n_real"] + r["n_auto"]
            if qs and qs not in strip_accents(f"{r['member_id']} {r['name']} {r['ban'] or ''}").lower():
                continue
            if (f == self.FILTERS[1] and r["status"] != "active") or (f == self.FILTERS[2] and r["status"] != "inactive") \
                    or (f == self.FILTERS[3] and nf != 0) or (f == self.FILTERS[4] and not (0 < nf < WEAK_N)):
                continue
            keep.append(r)
        key = {"id": lambda r: r["member_id"], "name": lambda r: strip_accents(r["name"] or "").lower(), "ban": lambda r: r["ban"] or "",
               "status": lambda r: r["status"], "faces": lambda r: r["n_real"] + r["n_auto"], "aug": lambda r: r["n_aug"]}[self.sort[0]]
        keep.sort(key=key, reverse=self.sort[1])
        keep_sel = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        for r in keep:
            nf = r["n_real"] + r["n_auto"]
            tag = ("off",) if r["status"] != "active" else (("noface",) if nf == 0 else (("weak",) if nf < WEAK_N else ()))
            self.tree.insert("", "end", iid=r["member_id"], tags=tag,
                             values=(r["member_id"], r["name"], r["ban"] or "", "Hoạt động" if r["status"] == "active" else "Đã nghỉ", nf, r["n_aug"]))
        for s in keep_sel:
            if self.tree.exists(s):
                self.tree.selection_set(s)
        self.count.configure(text=f"{len(keep)}/{n_all} thành viên · {n_noface} người chưa có mặt")

    def on_show(self):
        self.refresh()

    def add(self):
        MemberDialog(self.app, None, on_saved=self._added)

    def _added(self, mid):
        if messagebox.askyesno("Đăng ký mặt", f"Đăng ký khuôn mặt cho {mid} ngay bây giờ bằng webcam?"):
            self.app.goto("capture", mid)

    def edit(self):
        mid = self.sel()
        if mid:
            MemberDialog(self.app, self.app.ms.get_member(mid))

    def capture(self):
        mid = self.sel()
        if mid:
            self.app.goto("capture", mid)

    def photos(self):
        mid = self.sel()
        if mid:
            self.app.goto("import", mid)

    def samples(self):
        mid = self.sel()
        if mid:
            SamplesDialog(self.app, mid)

    def delete(self):
        mid = self.sel()
        if not mid:
            return
        m = self.app.ms.get_member(mid)
        ok, purge = ask_confirm(self, "Xoá thành viên", f"Xoá VĨNH VIỄN {mid} – {m['name']} cùng toàn bộ dữ liệu khuôn mặt (ảnh mẫu, embedding)?\n"
                                "Việc này không hoàn tác được. Nhớ xoá cả ảnh gốc ở nơi khác và các bản sao lưu cũ.",
                                "Xoá vĩnh viễn", check="Xoá cả lịch sử điểm danh của người này", danger=True)
        if ok:
            n = self.app.ms.delete_member(mid, purge_events=purge)
            self.app.refresh_all()
            self.app.toast(f"Đã xoá {mid} ({n} mẫu).")


class MemberPicker(ttk.Frame):
    """Combobox chọn thành viên (MSSV – Họ tên)."""

    def __init__(self, parent, app, width=34):
        super().__init__(parent)
        self.app, self.var, self.ids = app, tk.StringVar(), []
        self.cb = ttk.Combobox(self, textvariable=self.var, state="readonly", width=width)
        self.cb.pack(side="left", fill="x", expand=True)
        ttk.Button(self, text="Mới…", width=6, command=lambda: MemberDialog(app, None, on_saved=self._created)).pack(side="left", padx=(6, 0))

    def _created(self, mid):
        self.reload()
        self.select(mid)

    def reload(self):
        keep = self.get()
        rows = [m for m in self.app.ms.list_members("active")]
        self.ids = [m["member_id"] for m in rows]
        self.cb.configure(values=[member_label(m) for m in rows])
        self.select(keep)

    def select(self, mid):
        if mid in self.ids:
            self.cb.current(self.ids.index(mid))

    def get(self):
        i = self.cb.current()
        return self.ids[i] if 0 <= i < len(self.ids) else None


class CaptureTab(Tab):
    key, title = "capture", "Đăng ký mặt"
    NAMES = {"thang": "Nhìn THẲNG vào camera", "quay1": "Quay đầu sang MỘT bên (khoảng 45°)", "quay2": "Quay sang BÊN KIA (khoảng 45°)",
             "ngua": "Ngửa đầu nhẹ", "cui": "Cúi đầu nhẹ"}
    SHORT = {"thang": "Nhìn thẳng", "quay1": "Quay một bên", "quay2": "Quay bên kia", "ngua": "Ngửa nhẹ", "cui": "Cúi nhẹ"}

    def __init__(self, app):
        super().__init__(app.nb, padding=14)
        self.app = app
        self.cam, self.stop_evt, self.cancelled, self.running, self.discard = None, threading.Event(), False, False, False
        self.state, self.counts, self.cur, self.ticking = ("", (200, 200, 200)), [0] * len(POSES), 0, False
        left = ttk.Frame(self, width=300)
        left.pack(side="left", fill="y", padx=(0, 16))
        left.pack_propagate(False)
        ttk.Label(left, text="1. Chọn thành viên", style="H2.TLabel").pack(anchor="w")
        self.picker = MemberPicker(left, app, width=24)
        self.picker.pack(fill="x", pady=(6, 14))
        ttk.Label(left, text="2. Bắt đầu chụp", style="H2.TLabel").pack(anchor="w")
        self.aug = tk.BooleanVar(value=bool(app.be.cfg["enroll"]["augment"]))
        ttk.Checkbutton(left, text="Tạo thêm bản giả lập webcam (khuyên dùng)", variable=self.aug).pack(anchor="w", pady=(6, 2))
        ttk.Label(left, text="Ảnh mới được CỘNG DỒN vào ảnh cũ, không mất gì.", style="Mute.TLabel", wraplength=280).pack(anchor="w")
        bar = ttk.Frame(left)
        bar.pack(fill="x", pady=12)
        self.btn_start = ttk.Button(bar, text="Bắt đầu chụp", style="Accent.TButton", command=self.start)
        self.btn_start.pack(side="left", fill="x", expand=True)
        self.btn_stop = ttk.Button(bar, text="Dừng", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=(8, 0))
        ttk.Label(left, text="Các tư thế", style="H2.TLabel").pack(anchor="w", pady=(6, 4))
        self.chips = []
        for k, _ in POSES:
            row = ttk.Frame(left)
            row.pack(fill="x", pady=2)
            a = ttk.Label(row, text=self.SHORT[k], width=14)
            a.pack(side="left")
            b = ttk.Label(row, text="chờ", style="Mute.TLabel")
            b.pack(side="left")
            self.chips.append(b)
        ttk.Label(left, text="Mẹo: ngồi cách camera 40–60 cm, đủ sáng từ phía trước, không đeo khẩu trang hay kính tối màu. "
                             "Mỗi tư thế tự bỏ qua sau 25 giây nếu chưa đạt.", style="Mute.TLabel", wraplength=280, justify="left").pack(anchor="w", pady=(12, 0))
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        self.instr = tk.StringVar(value="Chọn thành viên rồi bấm \"Bắt đầu chụp\"")
        ttk.Label(right, textvariable=self.instr, style="Big.TLabel").pack(anchor="w")
        self.hint = tk.StringVar()
        self.hint_lab = ttk.Label(right, textvariable=self.hint, style="Mute.TLabel")
        self.hint_lab.pack(anchor="w", pady=(2, 8))
        self.blank = tk.PhotoImage(width=640, height=480)
        self.preview = tk.Label(right, image=self.blank, text="Camera đang tắt", compound="center", bg=C["dark"], fg="#9ca3af", font=("TkDefaultFont", 13))
        self.preview.pack(anchor="nw")

    def on_show(self):
        self.picker.reload()

    def on_hide(self):
        self.abort()

    def abort(self):
        self.cancelled = self.discard = True
        self.stop_evt.set()
        if not self.running:
            self.app.close_camera()
            self._idle()

    def _idle(self):
        self.cam, self.ticking = None, False
        self.btn_start.configure(state="normal"); self.btn_stop.configure(state="disabled")
        self.preview.configure(image=self.blank, text="Camera đang tắt", compound="center")

    def start(self):
        mid = self.picker.get()
        if not mid:
            return messagebox.showinfo("Chưa chọn thành viên", "Hãy chọn (hoặc tạo mới) thành viên trước.")
        self.mid = mid
        self.counts, self.cur, self.state = [0] * len(POSES), 0, ("", (200, 200, 200))
        self.cancelled = self.discard = False
        self.stop_evt = threading.Event()
        self._chips()
        self.btn_start.configure(state="disabled"); self.btn_stop.configure(state="normal")
        self.instr.set("Đang mở camera…")
        self.hint.set("")
        self.app.open_camera("capture", self._begin, self._cam_fail)

    def stop(self):
        self.cancelled = True
        self.stop_evt.set()
        self.instr.set("Đang dừng…")

    def _cam_fail(self, e):
        self._idle()
        self.instr.set("Không mở được camera")
        messagebox.showerror("Camera", friendly(e) + "\n\nĐóng ứng dụng khác đang dùng camera, hoặc đổi số camera ở tab Cài đặt.")

    def _begin(self, cam):
        self.cam, self.running, self.ticking = cam, True, True
        self.instr.set(self.NAMES["thang"])
        stop_evt, be = self.stop_evt, self.app.be

        def job():
            eng = be.engine()

            def gen():
                last = None
                while not stop_evt.is_set() and not cam.err:
                    fr = cam.frame()
                    if fr is None or fr is last:
                        time.sleep(0.02)
                        continue
                    last = fr
                    yield fr

            def show(frame, msg, col):
                self.state = (msg, col)
                return stop_evt.is_set()
            return capture_frames(eng, be.cfg, gen(), log=lambda *a, **k: None, show=show)
        self.app.run_task(job, self._captured, lambda e: (self._finish_cam(), self.app.show_error(e)), busy="Đang chụp…")
        self._tick()

    def _finish_cam(self):
        self.running = False
        self.app.close_camera()
        self._idle()

    def _tick(self):
        if not self.ticking:
            return
        if self.cam is not None:
            if self.cam.err:
                self.stop_evt.set(); self.instr.set(self.cam.err)
            fr = self.cam.frame()
            if fr is not None:
                self._update_state()
                img = cv2.flip(fr, 1)
                h, w = img.shape[:2]
                cv2.ellipse(img, (w // 2, h // 2), (int(w * 0.17), int(h * 0.38)), 0, 0, 360, self.state[1], 3)
                self.photo = to_photo(fit(img, 640, 480))
                self.preview.configure(image=self.photo, text="")
        self.after(40, self._tick)

    def _update_state(self):
        msg, col = self.state
        n = self.app.be.cfg["enroll"]["frames_per_pose"]
        idx = next((i for i, (_, p) in enumerate(POSES) if msg.startswith(p)), None)
        if idx is not None:
            self.cur = idx
            m = re.search(r"OK (\d+)/(\d+)", msg)
            if m:
                self.counts[idx] = int(m.group(1))
            self.instr.set(self.NAMES[POSES[idx][0]])
            self.hint.set("Tốt! Giữ yên…" if col == (60, 200, 60) else "Làm theo hướng dẫn, giữ mặt trong khung oval.")
        elif msg:
            self.hint.set("Đưa mặt vào gần hơn / chỗ sáng hơn, nhìn vào khung oval.")
        self._chips(n)

    def _chips(self, n=None):
        n = n or self.app.be.cfg["enroll"]["frames_per_pose"]
        for i, b in enumerate(self.chips):
            c = self.counts[i]
            if i < self.cur:
                b.configure(text=f"✓ {c}/{n}" if c >= n else f"bỏ qua ({c}/{n})", foreground=C["ok"] if c >= n else C["warn"])
            elif i == self.cur and self.running:
                b.configure(text=f"… {c}/{n}", foreground=C["accent"])
            else:
                b.configure(text="chờ" if not c else f"{c}/{n}", foreground=C["mute"])

    def _captured(self, got):
        self._finish_cam()
        n = self.app.be.cfg["enroll"]["frames_per_pose"]
        per = {k: sum(1 for _, _, p in got if p == k) for k, _ in POSES}
        for i, (k, _) in enumerate(POSES):
            self.counts[i] = per[k]
        self.cur = len(POSES)
        self._chips(n)
        if self.discard:
            return
        if not got:
            self.instr.set("Chưa chụp được khung nào")
            return messagebox.showinfo("Không có ảnh", "Chưa có khung hình nào đạt yêu cầu. Kiểm tra ánh sáng và khoảng cách rồi chụp lại.")
        if self.cancelled and not messagebox.askyesno("Đã dừng", f"Lưu {len(got)} ảnh đã chụp được?"):
            self.instr.set("Đã huỷ — không lưu gì")
            return
        missing = [f"{self.SHORT[k]} ({per[k]}/{n})" for k, _ in POSES if per[k] < n]
        header = ("Tư thế chưa đủ: " + ", ".join(missing) + ". Có thể chụp lại để bổ sung — ảnh mới được cộng dồn.") if missing else ""
        mid, aug, be = self.mid, self.aug.get(), self.app.be
        self.instr.set("Đang kiểm tra và lưu ảnh…")

        def job():
            st = be.new_store()
            try:
                eng = be.engine(st)
                return enroll_images(st, eng, be.cfg, mid, [(nm, fr) for nm, fr, _ in got], source="webcam", pose=None, augment=aug, force=False)
            finally:
                st.close()

        def done(rep):
            self.instr.set(f"Đã lưu {len(rep['accepted'])} ảnh cho {mid}")
            self.app.refresh_all()
            self.app.toast(f"Đăng ký xong {mid}: nhận {len(rep['accepted'])}, loại {len(rep['rejected'])}. Service tự nạp lại trong vài giây.")
            ReportWindow(self.app, [rep], "Kết quả đăng ký", header=header)
        self.app.run_task(job, done, busy="Đang lưu ảnh…")


class ImportTab(Tab):
    key, title = "import", "Nhập ảnh"

    def __init__(self, app):
        super().__init__(app.nb, padding=14)
        self.app, self.files = app, []
        a = ttk.LabelFrame(self, text="  Thêm ảnh cho MỘT thành viên  ", padding=14)
        a.pack(fill="x")
        r = ttk.Frame(a)
        r.pack(fill="x")
        ttk.Label(r, text="Thành viên:").pack(side="left")
        self.picker = MemberPicker(r, app)
        self.picker.pack(side="left", padx=8)
        ttk.Button(r, text="Chọn ảnh…", command=self.choose).pack(side="left", padx=(8, 0))
        self.lab = ttk.Label(r, text="chưa chọn ảnh", style="Mute.TLabel")
        self.lab.pack(side="left", padx=10)
        r2 = ttk.Frame(a)
        r2.pack(fill="x", pady=(10, 0))
        self.dry1, self.aug1 = tk.BooleanVar(value=True), tk.BooleanVar(value=bool(app.be.cfg["enroll"]["augment"]))
        ttk.Checkbutton(r2, text="Chạy thử (chỉ xem ảnh nào được nhận, chưa lưu)", variable=self.dry1).pack(side="left")
        ttk.Checkbutton(r2, text="Tạo bản giả lập webcam", variable=self.aug1).pack(side="left", padx=16)
        ttk.Button(r2, text="Nhập ảnh", style="Accent.TButton", command=self.run_single).pack(side="right")
        ttk.Label(a, text="Khuyên dùng từ 8 ảnh: thẳng, ±45° trái/phải, ngửa nhẹ, cúi nhẹ; ánh sáng khác nhau; mặt từ 120 px.", style="Mute.TLabel").pack(anchor="w", pady=(8, 0))

        b = ttk.LabelFrame(self, text="  Nhập NHIỀU người cùng lúc  ", padding=14)
        b.pack(fill="x", pady=(16, 0))
        ttk.Label(b, text="Thư mục gốc chứa các thư mục con đặt tên  Họ Tên_MSSV_Ban  (hoặc chỉ MSSV nếu có manifest.csv). "
                          "Cũng nhận trực tiếp file .zip xuất từ web thu thập Face ID (dataset/<MSSV>/…, manifest.csv).",
                  wraplength=860, justify="left").pack(anchor="w")
        r3 = ttk.Frame(b)
        r3.pack(fill="x", pady=(10, 0))
        self.src = tk.StringVar()
        ttk.Entry(r3, textvariable=self.src, width=62).pack(side="left")
        ttk.Button(r3, text="Thư mục…", command=lambda: self.src.set(filedialog.askdirectory(title="Chọn thư mục gốc") or self.src.get())).pack(side="left", padx=(8, 0))
        ttk.Button(r3, text="File .zip…", command=lambda: self.src.set(filedialog.askopenfilename(title="Chọn file zip", filetypes=[("Zip", "*.zip")]) or self.src.get())).pack(side="left", padx=(6, 0))
        r4 = ttk.Frame(b)
        r4.pack(fill="x", pady=(10, 0))
        self.dry2, self.create2 = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
        self.aug2, self.force2 = tk.BooleanVar(value=bool(app.be.cfg["enroll"]["augment"])), tk.BooleanVar(value=False)
        ttk.Checkbutton(r4, text="Chạy thử (không lưu gì)", variable=self.dry2).pack(side="left")
        ttk.Checkbutton(r4, text="Tự tạo thành viên còn thiếu", variable=self.create2).pack(side="left", padx=14)
        ttk.Checkbutton(r4, text="Tạo bản giả lập", variable=self.aug2).pack(side="left")
        ttk.Checkbutton(r4, text="Bỏ qua kiểm tra trùng người khác (chỉ khi chắc chắn)", variable=self.force2).pack(side="left", padx=14)
        ttk.Button(r4, text="Nhập thư mục / zip", style="Accent.TButton", command=self.run_folder).pack(side="right")

    def on_show(self):
        self.picker.reload()

    def choose(self):
        fs = filedialog.askopenfilenames(title="Chọn ảnh khuôn mặt", filetypes=IMG_TYPES)
        if fs:
            self.files = list(fs)
            self.lab.configure(text=f"đã chọn {len(fs)} ảnh")

    def run_single(self):
        mid = self.picker.get()
        if not mid:
            return messagebox.showinfo("Chưa chọn thành viên", "Hãy chọn thành viên trước.")
        if not self.files:
            return messagebox.showinfo("Chưa chọn ảnh", "Bấm \"Chọn ảnh…\" trước.")
        files, dry, aug, be = list(self.files), self.dry1.get(), self.aug1.get(), self.app.be

        def job():
            st = be.new_store()
            try:
                eng = be.engine(st)
                imgs = [(Path(p).name, read_image(p, be.cfg["enroll"]["max_side"])) for p in files]
                return [enroll_images(st, eng, be.cfg, mid, imgs, source="photo", pose=None, augment=aug, force=False, dry_run=dry)]
            finally:
                st.close()
        self.app.run_task(job, lambda reps: self._done(reps, dry, "Kết quả nhập ảnh"), busy="Đang kiểm tra ảnh…")

    def run_folder(self):
        path = self.src.get().strip()
        if not path or not Path(path).exists():
            return messagebox.showinfo("Chưa chọn nguồn", "Chọn một thư mục hoặc file .zip hợp lệ.")
        dry, create, aug, force, be = self.dry2.get(), self.create2.get(), self.aug2.get(), self.force2.get(), self.app.be

        def job():
            tmp, st = None, be.new_store()
            try:
                eng = be.engine(st)
                root, names = Path(path), {}
                if root.suffix.lower() == ".zip":
                    tmp = tempfile.mkdtemp(prefix="faceid_zip_")
                    safe_extract(root, tmp)
                    root = find_dataset_root(tmp)
                names = read_manifest(root)
                reps = []
                for sub in sorted(p for p in root.iterdir() if p.is_dir()):
                    name, mssv, ban = parse_label(sub.name)
                    if mssv in names:
                        nm, grp = names[mssv]
                        name, ban = nm or name, (grp if grp in BAN_CHOICES[1:] else ban)
                    if not mssv:
                        reps.append(dict(member_id=sub.name, accepted=[], rejected=[(sub.name, "ten_thu_muc_khong_co_MSSV")], warnings=[]))
                        continue
                    created = False
                    if st.get_member(mssv) is None:
                        if not create or not name:
                            reps.append(dict(member_id=mssv, accepted=[], rejected=[(sub.name, "chua_co_thanh_vien_va_thieu_ten")], warnings=[]))
                            continue
                        st.add_member(mssv, name, ban)
                        created = True
                    imgs = [(p.name, read_image(p, be.cfg["enroll"]["max_side"])) for p in list_images(sub)]
                    reps.append(enroll_images(st, eng, be.cfg, mssv, imgs, source="folder", augment=aug, force=force, dry_run=dry))
                    if dry and created:
                        st.delete_member(mssv)             # chạy thử không để lại gì
                return reps
            finally:
                st.close()
                if tmp:
                    import shutil
                    shutil.rmtree(tmp, ignore_errors=True)
        self.app.run_task(job, lambda reps: self._done(reps, dry, "Kết quả nhập thư mục"), busy="Đang nhập ảnh…")

    def _done(self, reps, dry, title):
        self.app.refresh_all()
        if not dry:
            self.app.toast(f"Đã nhập xong: nhận {sum(len(r['accepted']) for r in reps)} ảnh. Service tự nạp lại trong vài giây.")
        ReportWindow(self.app, reps, title, dry=dry)


class LiveTab(Tab):
    key, title = "live", "Điểm danh thử"

    def __init__(self, app):
        super().__init__(app.nb, padding=14)
        self.app, self.cam, self.stop_evt, self.res, self.ticking = app, None, threading.Event(), None, False
        self.shown, self.running = None, False
        left = ttk.Frame(self, width=300)
        left.pack(side="left", fill="y", padx=(0, 16))
        left.pack_propagate(False)
        ttk.Label(left, text="Thử nhận diện trực tiếp", style="H2.TLabel").pack(anchor="w")
        ttk.Label(left, text="Chỉ để kiểm tra: KHÔNG ghi điểm danh vào cơ sở dữ liệu. Dùng đúng ngưỡng và luật như service điểm danh thật.",
                  style="Mute.TLabel", wraplength=280, justify="left").pack(anchor="w", pady=(4, 10))
        bar = ttk.Frame(left)
        bar.pack(fill="x")
        self.btn = ttk.Button(bar, text="Bật camera", style="Accent.TButton", command=self.toggle)
        self.btn.pack(side="left", fill="x", expand=True)
        self.rule = ttk.Label(left, style="Mute.TLabel", wraplength=280)
        self.rule.pack(anchor="w", pady=8)
        ttk.Label(left, text="Đang thấy", style="H2.TLabel").pack(anchor="w", pady=(8, 2))
        self.seen = tk.Text(left, height=6, width=34, relief="flat", bg=C["card"], state="disabled", wrap="word")
        self.seen.pack(fill="x")
        ttk.Label(left, text="Đã nhận ra (lần đầu trong phiên thử)", style="H2.TLabel").pack(anchor="w", pady=(12, 2))
        self.hist = tk.Listbox(left, height=8, relief="flat", bg=C["card"], activestyle="none")
        self.hist.pack(fill="both", expand=True)
        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        self.hint = tk.StringVar(value="Bấm \"Bật camera\" để bắt đầu")
        ttk.Label(right, textvariable=self.hint, style="Mute.TLabel").pack(anchor="w", pady=(0, 6))
        self.blank = tk.PhotoImage(width=640, height=480)
        self.preview = tk.Label(right, image=self.blank, text="Camera đang tắt", compound="center", bg=C["dark"], fg="#9ca3af", font=("TkDefaultFont", 13))
        self.preview.pack(anchor="nw")

    def on_show(self):
        m = self.app.be.cfg["matching"]
        self.rule.configure(text=f"Luật hiện tại: {m['method']}, ngưỡng {m['threshold']}, margin {m['margin']}")

    def on_hide(self):
        if self.running:
            self.stop()

    def toggle(self):
        self.stop() if self.running else self.start()

    def start(self):
        self.stop_evt = threading.Event()
        self.btn.configure(state="disabled")
        self.hist.delete(0, "end")
        self.hint.set("Đang mở camera…")
        self.app.open_camera("live", self._begin, self._fail)

    def _fail(self, e):
        self._idle()
        messagebox.showerror("Camera", friendly(e))

    def _idle(self):
        self.running, self.cam, self.ticking = False, None, False
        self.btn.configure(text="Bật camera", state="normal")
        self.preview.configure(image=self.blank, text="Camera đang tắt", compound="center")
        self.hint.set("Bấm \"Bật camera\" để bắt đầu")

    def stop(self):
        self.stop_evt.set()
        self.app.close_camera()
        if not self.running:
            self._idle()

    def _begin(self, cam):
        self.cam, self.running, self.ticking, self.res = cam, True, True, None
        self.btn.configure(text="Tắt camera", state="normal")
        self.hint.set("Đang nạp dữ liệu nhận diện…")
        stop_evt, be = self.stop_evt, self.app.be

        def job():
            st = be.new_store()
            try:
                eng = be.engine(st)
                cfg = be.cfg
                m, t, q = cfg["matching"], cfg["tracking"], cfg["live_quality"]
                g, info = st.compile_gallery(m["method"], m["threshold"], m["margin"], m["topk"], m["max_templates_per_id"], cfg["enroll"]["aug_weight"])
                members = {x["member_id"]: x for x in st.list_members()}
            finally:
                st.close()
            if info["members"] == 0:
                raise RuntimeError("Chưa có thành viên nào có dữ liệu khuôn mặt. Hãy đăng ký mặt trước.")
            tracker = FaceTracker(g, t["confirm_frames"], t["window"], t["min_vote_ratio"], t["iou_thr"], t["ttl_s"], 60.0)
            interval, last, lastfr, ev_id = 1.0 / max(t["fps"], 0.5), 0.0, None, 0
            while not stop_evt.is_set() and not cam.err:
                now = time.time()
                fr = cam.frame()
                if now - last < interval or fr is None or fr is lastfr:
                    time.sleep(0.01)
                    continue
                last, lastfr = now, fr
                faces = eng.analyse_all(fr, max_faces=t["max_faces"], min_side=min(q["min_face_px"], 60))
                good, skipped = [], {}
                for f in faces:
                    ok, why = quality_gate(f, **q)
                    if ok:
                        good.append(f)
                    else:
                        skipped[why] = skipped.get(why, 0) + 1
                events, display = tracker.update(good, now)
                self.res = dict(display=display, skipped=skipped, members=members, events=events, n=len(faces), seq=ev_id)
                ev_id += 1
        self.app.run_task(job, lambda _: self._idle(), lambda e: (self.stop(), self._idle(), self.app.show_error(e)), busy="Đang nhận diện…")
        self._tick()

    def _tick(self):
        if not self.ticking:
            return
        cam = self.cam
        if cam is not None and cam.frame() is not None:
            img = cv2.flip(cam.frame(), 1)
            w = img.shape[1]
            res = self.res
            if res:
                for d in res["display"]:
                    x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                    x1, x2 = w - x2, w - x1
                    col = (60, 200, 60) if d["confirmed"] else ((0, 200, 230) if d["identity"] != UNKNOWN else (60, 60, 230))
                    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                    nm = res["members"].get(d["identity"], {}).get("name", d["identity"]) if d["identity"] != UNKNOWN else "UNKNOWN"
                    cv2.putText(img, f"{strip_accents(str(nm))[:22]} {d['score']:.2f}", (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                if res["seq"] != self.shown:
                    self.shown = res["seq"]
                    self._update_side(res)
            self.photo = to_photo(fit(img, 640, 480))
            self.preview.configure(image=self.photo, text="")
        self.after(40, self._tick)

    def _update_side(self, res):
        lines = []
        for d in res["display"]:
            if d["identity"] == UNKNOWN:
                lines.append(f"Người lạ / chưa chắc (điểm {d['score']:.2f})")
            else:
                nm = res["members"].get(d["identity"], {}).get("name", d["identity"])
                lines.append(f"{'✓' if d['confirmed'] else '…'} {nm} – {d['identity']} ({d['score']:.2f}, {d['frames']} khung)")
        self.seen.configure(state="normal")
        self.seen.delete("1.0", "end")
        self.seen.insert("end", "\n".join(lines) or "Không thấy khuôn mặt đạt chuẩn")
        self.seen.configure(state="disabled")
        if not res["display"] and res["skipped"]:
            why = max(res["skipped"], key=res["skipped"].get)
            self.hint.set(SKIP_VI.get(why, why))
        elif res["display"]:
            self.hint.set("")
        for ev in res["events"]:
            nm = res["members"].get(ev["identity"], {}).get("name", ev["identity"])
            self.hist.insert(0, f"{time.strftime('%H:%M:%S')}  {nm} ({ev['identity']})  {ev['score']:.2f}")


class MaintTab(Tab):
    key, title = "maint", "Bảo trì"

    def __init__(self, app):
        super().__init__(app.nb, padding=14)
        self.app, self.busy = app, False
        grid = ttk.Frame(self)
        grid.pack(fill="x")
        ns = lambda **k: k
        items = [
            ("Kiểm tra hệ thống", "Model, cơ sở dữ liệu, camera, tốc độ, portal.", mg.cmd_doctor, ns(camera=True), None, False),
            ("Hiệu chỉnh ngưỡng (xem đề xuất)", "Đo trên dữ liệu hiện có, CHƯA ghi gì.", mg.cmd_calibrate, ns(mode="loo", folder=None, far=0.01, apply=False, force_apply=False, no_degrade=False), None, False),
            ("Hiệu chỉnh và ÁP DỤNG", "Ghi ngưỡng đề xuất vào config.json nếu đủ tin cậy.", mg.cmd_calibrate, ns(mode="loo", folder=None, far=0.01, apply=True, force_apply=False, no_degrade=False),
             "Ghi ngưỡng nhận diện mới vào config.json? Nên làm sau khi đã đăng ký thêm nhiều người.", False),
            ("Tính lại embedding", "Chỉ cần sau khi ĐỔI model nhận diện.", mg.cmd_reembed, ns(), "Tính lại toàn bộ embedding bằng model hiện tại? Có thể mất vài phút.", False),
            ("Sao lưu dữ liệu", "Lưu bản sao faceid.db vào thư mục backups/.", mg.cmd_backup, ns(out="backups"), None, False),
            ("Tải model", "Tải det_500m + w600k_mbf từ InsightFace (cần Internet).", mg.cmd_fetch_models, ns(), None, False),
            ("Đồng bộ thành viên từ portal", "Cần PORTAL_TOKEN. Portal ghi đè tên/ban/trạng thái.", mg.cmd_sync_members, ns(since=None, deactivate_missing=False), None, False),
            ("Gửi điểm danh lên portal", "Đẩy các lượt điểm danh đang chờ.", mg.cmd_sync_events, ns(batch=200), None, False),
            ("Xuất CSV điểm danh", "Dự phòng khi portal chưa dùng được → thư mục exports/.", mg.cmd_export_csv, ns(out=None, session=None), None, False),
        ]
        self.btns = []
        for i, (t, d, fn, a, conf, _) in enumerate(items):
            f = ttk.Frame(grid, padding=(0, 4))
            f.grid(row=i // 3, column=i % 3, sticky="nw", padx=(0, 16), pady=2)
            b = ttk.Button(f, text=t, width=30, command=lambda t=t, fn=fn, a=a, conf=conf: self.run(t, fn, a, conf))
            b.pack(anchor="w")
            ttk.Label(f, text=d, style="Mute.TLabel", wraplength=250).pack(anchor="w")
            self.btns.append(b)
        row = ttk.Frame(self)
        row.pack(fill="x", pady=(10, 4))
        ttk.Button(row, text="Mở thư mục dữ liệu", command=lambda: open_path(data_dir(self.app.be.cfg))).pack(side="left")
        ttk.Button(row, text="Xoá log", command=self.clear).pack(side="left", padx=8)
        mono = "Consolas" if "Consolas" in tkfont.families() else "DejaVu Sans Mono"
        wrap = ttk.Frame(self)
        wrap.pack(fill="both", expand=True)
        self.log = tk.Text(wrap, bg="#0f172a", fg="#e2e8f0", font=(mono, 10), relief="flat", wrap="word", state="disabled", padx=10, pady=8)
        sb = ttk.Scrollbar(wrap, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        self.log.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        for tag, col in (("ok", "#4ade80"), ("bad", "#f87171"), ("warn", "#fbbf24"), ("head", "#60a5fa")):
            self.log.tag_configure(tag, foreground=col)

    def clear(self):
        self.log.configure(state="normal"); self.log.delete("1.0", "end"); self.log.configure(state="disabled")

    def append(self, text, tag=None):
        self.log.configure(state="normal")
        for line in text.splitlines(keepends=True):
            t = tag or ("bad" if "[LOI]" in line or "LỖI" in line else "ok" if "[OK]" in line else "warn" if line.lstrip().startswith("!") else None)
            self.log.insert("end", line, t)
        self.log.see("end")
        self.log.configure(state="disabled")

    def run(self, title, fn, args, confirm):
        if self.busy:
            return messagebox.showinfo("Đang bận", "Chờ tác vụ trước chạy xong.")
        if confirm and not messagebox.askyesno(title, confirm):
            return
        self.busy = True
        for b in self.btns:
            b.configure(state="disabled")
        self.append(f"\n=== {title}  ({time.strftime('%H:%M:%S')}) ===\n", "head")
        post = self.app.post

        def job():
            w = LogWriter(lambda s: post(lambda s=s: self.append(s)))
            code = 0
            with contextlib.redirect_stdout(w):
                try:
                    fn(NS(**args), load_config())
                except SystemExit as e:
                    code = e.code
                except Exception as e:
                    print(f"LỖI: {friendly(e)}")
                    log_error(traceback.format_exc())
                    code = 1
            return code

        def done(code):
            self.busy = False
            for b in self.btns:
                b.configure(state="normal")
            if isinstance(code, str):
                self.append(code + "\n", "bad")
            elif code:
                self.append("Xong — có mục LỖI, xem các dòng đỏ ở trên.\n", "bad")
            else:
                self.append("Xong.\n", "ok")
            self.app.be.reload_cfg()
            self.app.refresh_all()
        self.app.run_task(job, done, lambda e: (setattr(self, "busy", False), self.app.show_error(e)), busy=f"{title}…")


class SettingsTab(Tab):
    key, title = "settings", "Cài đặt"

    def __init__(self, app):
        super().__init__(app.nb, padding=18)
        self.app = app
        cfg = app.be.cfg
        f = ttk.LabelFrame(self, text="  Camera & thiết bị  ", padding=14)
        f.pack(fill="x")
        self.cam = tk.IntVar(value=cfg["camera"]["index"])
        self.prov = tk.StringVar(value=cfg["models"].get("provider", "cpu"))
        ttk.Label(f, text="Số thứ tự camera:").grid(row=0, column=0, sticky="w", pady=6)
        ttk.Spinbox(f, from_=0, to=9, textvariable=self.cam, width=5).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Button(f, text="Dò camera", command=self.probe).grid(row=0, column=2, padx=8)
        self.probe_lab = ttk.Label(f, style="Mute.TLabel")
        self.probe_lab.grid(row=0, column=3, sticky="w")
        ttk.Label(f, text="Bộ xử lý:").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Combobox(f, textvariable=self.prov, values=["cpu", "cuda", "directml", "auto"], state="readonly", width=10).grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(f, text="cpu = luôn chạy được. cuda/directml cần cài thêm (xem README mục 2.1).", style="Mute.TLabel").grid(row=1, column=2, columnspan=2, sticky="w")
        ttk.Button(f, text="Lưu cài đặt", style="Accent.TButton", command=self.save).grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))
        g = ttk.LabelFrame(self, text="  Luật nhận diện hiện tại  ", padding=14)
        g.pack(fill="x", pady=(16, 0))
        self.rule = ttk.Label(g, justify="left")
        self.rule.pack(anchor="w")
        ttk.Label(g, text="Muốn đổi ngưỡng: tab Bảo trì → Hiệu chỉnh (đo trên dữ liệu thật rồi mới ghi). Service điểm danh tự đọc lại sau khi khởi động lại.",
                  style="Mute.TLabel", wraplength=860).pack(anchor="w", pady=(6, 0))
        h = ttk.LabelFrame(self, text="  Dữ liệu  ", padding=14)
        h.pack(fill="x", pady=(16, 0))
        self.paths = ttk.Label(h, justify="left")
        self.paths.pack(anchor="w")
        self.refresh()

    def refresh(self):
        cfg = self.app.be.cfg
        m = cfg["matching"]
        self.rule.configure(text=f"method = {m['method']}    threshold = {m['threshold']}    margin = {m['margin']}    topk = {m['topk']}")
        self.paths.configure(text=f"Cơ sở dữ liệu: {data_dir(cfg) / 'faceid.db'}\nModel: {cfg['paths']['models_dir']}\nFile cấu hình: {cfg['_path']}")

    def on_show(self):
        self.refresh()

    def probe(self):
        cc = dict(self.app.be.cfg["camera"])
        self.app.close_camera()

        def job():
            from attendance_service import FrameSource
            ok = []
            for i in range(5):
                try:
                    FrameSource(i, cc).close()
                    ok.append(i)
                except Exception:
                    pass
            return ok
        self.app.run_task(job, lambda ok: self.probe_lab.configure(text=("Dùng được: " + ", ".join(map(str, ok))) if ok else "Không thấy camera nào"), busy="Đang dò camera…")

    def save(self):
        cfg = load_config()
        changed = cfg["models"].get("provider", "cpu") != self.prov.get()
        cfg["camera"]["index"] = int(self.cam.get())
        cfg["models"]["provider"] = self.prov.get()
        save_config(cfg)
        self.app.be.reload_cfg()
        if changed:
            self.app.be.reset_engine()
            self.app.preload_engine()
        self.app.toast("Đã lưu cài đặt.")
        self.refresh()


# ----------------------------------------------------------------------------- app
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)         # type: ignore[attr-defined]
        except Exception:
            pass
        os.chdir(HERE)                                              # đường dẫn tương đối (backups/, exports/) giống CLI
        self.title(f"{APP_TITLE} – Quản lý khuôn mặt")
        self.geometry("1120x740")
        self.minsize(980, 660)
        self.configure(bg=C["bg"])
        self.be = Backend()
        self.ms = self.be.new_store()
        self.q, self.busy_n, self.cam, self.cam_owner, self.current = queue.Queue(), 0, None, None, None
        self._style()
        head = tk.Frame(self, bg=C["accent"])
        head.pack(fill="x")
        tk.Label(head, text="  Club Face ID", bg=C["accent"], fg="white", font=(self.base_font, 15, "bold"), pady=10).pack(side="left")
        self.eng_var = tk.StringVar()
        self.eng_lab = tk.Label(head, textvariable=self.eng_var, bg=C["accent"], fg="white", padx=14)
        self.eng_lab.pack(side="right")
        self.pb = ttk.Progressbar(head, mode="indeterminate", length=110)
        self.busy_var = tk.StringVar()
        self.busy_lab = tk.Label(head, textvariable=self.busy_var, bg=C["accent"], fg="#dbeafe")
        self.toast_var = tk.StringVar(value="Sẵn sàng.")
        tk.Label(self, textvariable=self.toast_var, anchor="w", bg=C["bg"], fg=C["mute"], padx=14, pady=6).pack(side="bottom", fill="x")
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=12, pady=(10, 0))
        self.tabs = {}
        for cls in (MembersTab, CaptureTab, ImportTab, LiveTab, MaintTab, SettingsTab):
            t = cls(self)
            self.tabs[t.key] = t
            self.nb.add(t, text=f"  {t.title}  ")
        self.nb.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.report_callback_exception = self._cb_error
        self.after(40, self._pump)
        self.preload_engine()
        self._tab_changed()

    # ---- style
    def _style(self):
        fams = set(tkfont.families())
        self.base_font = next((f for f in ("Segoe UI", "Roboto", "Noto Sans", "DejaVu Sans") if f in fams), "TkDefaultFont")
        for n in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            tkfont.nametofont(n).configure(family=self.base_font, size=10)
        s = ttk.Style(self)
        s.theme_use("clam")
        bf = self.base_font
        s.configure(".", background=C["bg"], foreground=C["ink"], font=(bf, 10))
        s.configure("TFrame", background=C["bg"]); s.configure("TLabel", background=C["bg"], foreground=C["ink"])
        s.configure("TLabelframe", background=C["bg"], bordercolor=C["line"]); s.configure("TLabelframe.Label", background=C["bg"], foreground=C["ink"], font=(bf, 10, "bold"))
        s.configure("TCheckbutton", background=C["bg"])
        s.configure("Mute.TLabel", foreground=C["mute"]); s.configure("H2.TLabel", font=(bf, 11, "bold")); s.configure("Big.TLabel", font=(bf, 17, "bold"), foreground=C["accent_d"])
        s.configure("TButton", padding=(12, 6), background="#e8ecf2", bordercolor=C["line"]); s.map("TButton", background=[("active", "#dbe2ec")])
        s.configure("Accent.TButton", background=C["accent"], foreground="white", bordercolor=C["accent"])
        s.map("Accent.TButton", background=[("active", C["accent_d"]), ("disabled", "#93b4f5")], foreground=[("disabled", "#eef2ff")])
        s.configure("Danger.TButton", background="#fee2e2", foreground=C["bad"], bordercolor="#fecaca"); s.map("Danger.TButton", background=[("active", "#fecaca")])
        s.configure("Treeview", rowheight=30, background=C["card"], fieldbackground=C["card"], bordercolor=C["line"])
        s.configure("Treeview.Heading", font=(bf, 10, "bold"), padding=6, background="#e8ecf2")
        s.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", C["ink"])])
        s.configure("TNotebook", background=C["bg"], borderwidth=0); s.configure("TNotebook.Tab", padding=(18, 9), font=(bf, 10, "bold"), background="#e8ecf2")
        s.map("TNotebook.Tab", background=[("selected", C["card"])])

    # ---- background tasks
    def post(self, fn):
        self.q.put(fn)

    def _pump(self):
        try:
            while True:
                try:
                    fn = self.q.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn()
                except Exception:
                    log_error(traceback.format_exc())
        finally:
            self.after(40, self._pump)

    def run_task(self, fn, done=None, fail=None, busy="Đang xử lý…"):
        self._busy(+1, busy)

        def work():
            try:
                res = fn()
            except SystemExit as e:
                err = RuntimeError(str(e.code))
                self.post(lambda err=err: self._end(fail or self.show_error, err))
            except Exception as e:
                log_error(traceback.format_exc())
                self.post(lambda err=e: self._end(fail or self.show_error, err))
            else:
                self.post(lambda res=res: self._end(done, res))
        threading.Thread(target=work, daemon=True).start()

    def _end(self, cb, arg):
        self._busy(-1)
        if cb:
            cb(arg)

    def _busy(self, d, text=""):
        self.busy_n = max(0, self.busy_n + d)
        if self.busy_n:
            if d > 0:
                self.busy_var.set(text)
            self.busy_lab.pack(side="right", padx=(0, 6)); self.pb.pack(side="right", padx=8); self.pb.start(12)
        else:
            self.pb.stop(); self.pb.pack_forget(); self.busy_lab.pack_forget()

    def show_error(self, exc):
        messagebox.showerror("Có lỗi", friendly(exc))

    def _cb_error(self, exc, val, tb):
        log_error("".join(traceback.format_exception(exc, val, tb)))
        messagebox.showerror("Lỗi không mong muốn", f"{val}\n\nChi tiết nằm trong data/gui.log")

    def toast(self, text):
        self.toast_var.set(text)

    def set_engine(self, text, ok):
        self.eng_var.set(text)
        self.eng_lab.configure(fg="white" if ok is not False else "#fecaca")

    def preload_engine(self):
        self.set_engine("Đang nạp mô hình…", None)

        def done(_):
            self.set_engine(f"Mô hình sẵn sàng · {self.be.provider_text()}", True)

        def fail(e):
            self.set_engine("Chưa nạp được mô hình", False)
            self.toast(friendly(e))
        self.run_task(lambda: self.be.engine(), done, fail, busy="Đang nạp mô hình…")

    # ---- camera hub (một nơi dùng tại một thời điểm)
    def open_camera(self, owner, ready, failed):
        self.close_camera()
        self.cam_owner = owner
        cc = dict(self.be.cfg["camera"])

        def done(cam):
            if self.cam_owner != owner:
                cam.close()
                return
            self.cam = cam
            ready(cam)

        def fail(e):
            if self.cam_owner == owner:
                self.cam_owner = None
                failed(e)
        self.run_task(lambda: Camera(cc["index"], cc), done, fail, busy="Đang mở camera…")

    def close_camera(self):
        self.cam_owner = None
        cam, self.cam = self.cam, None
        if cam:
            threading.Thread(target=cam.close, daemon=True).start()

    # ---- navigation
    def _tab_changed(self, e=None):
        new = self.nametowidget(self.nb.select())
        if self.current is not None and self.current is not new:
            self.current.on_hide()
        self.current = new
        new.on_show()

    def goto(self, key, mid=None):
        t = self.tabs[key]
        self.nb.select(t)
        if mid and hasattr(t, "picker"):
            t.picker.reload()
            t.picker.select(mid)

    def refresh_all(self):
        for t in self.tabs.values():
            if t is self.current or isinstance(t, MembersTab):
                t.refresh()

    def close(self):
        for t in self.tabs.values():
            try:
                t.on_hide()
            except Exception:
                pass
        if self.cam:
            self.cam.close()
        try:
            self.ms.close()
        except Exception:
            pass
        self.destroy()


def main():
    try:
        App().mainloop()
    except Exception:
        log_error(traceback.format_exc())
        r = tk.Tk(); r.withdraw()
        messagebox.showerror("Không khởi động được", traceback.format_exc()[-1500:])
        raise


if __name__ == "__main__":
    main()
