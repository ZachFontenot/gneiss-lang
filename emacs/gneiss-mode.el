;;; gneiss-mode.el --- Major mode for editing Gneiss source files -*- lexical-binding: t; -*-

;; Author: Gneiss Contributors
;; Version: 0.2.0
;; Package-Requires: ((emacs "28.1"))
;; Keywords: languages, lisp, gneiss
;; URL: https://github.com/ZachFontenot/gneiss-lang

;;; Commentary:

;; Major mode for the S-expression Gneiss programming language (.gneiss).
;;
;; Features:
;; - Balanced (...) and [...] delimiter handling with `#\...' char-literal
;;   syntax propertization so `#\"', `#\(', `#\;', `#\\' never break sexp motion.
;; - 2-space Scheme/Gneiss indentation with proper `[...]' binding/clause
;;   alignment and special-form rules for `define', `define-fn', `define-type',
;;   `define-record', `fn', `let', `match', `if', `module', `import', `export',
;;   and `decl'.
;; - Font-lock for Gneiss keywords, declarations, constructors/types, literals,
;;   and punctuation.
;; - Imenu navigation for types, records, declarations, functions, and values.
;; - Project-aware `gneiss-check-file' (C-c C-c), `gneiss-run-file' (C-c C-r),
;;   and `gneiss-format-buffer' (C-c C-f).
;;
;; Installation:
;;   (add-to-list 'load-path "/path/to/gneiss-lang/emacs")
;;   (require 'gneiss-mode)

;;; Code:

(require 'cl-lib)
(require 'compile)
(require 'lisp-mode)
(require 'prog-mode)

(defgroup gneiss nil
  "Major mode for the Gneiss programming language."
  :group 'languages
  :prefix "gneiss-")

(defcustom gneiss-indent-offset 2
  "Number of spaces for body indentation in `gneiss-mode'."
  :type 'integer
  :safe #'integerp
  :group 'gneiss)

(defcustom gneiss-executable "gneiss"
  "Command name or path of the Gneiss executable."
  :type 'string
  :group 'gneiss)

(defcustom gneiss-source-roots nil
  "Relative or absolute source roots passed via `--root' when checking/running."
  :type '(repeat string)
  :group 'gneiss)

(defcustom gneiss-stdlib-dir nil
  "Directory containing the gneiss standard library modules (the stdlib root).
When unset, use the GNEISS_LIB environment variable."
  :type '(choice (const :tag "Use GNEISS_LIB" nil) directory)
  :group 'gneiss)

(defcustom gneiss-sysroot-dir nil
  "Full Gneiss sysroot directory containing stdlib, tools and compiler.
When unset, use GNEISS_HOME or let the executable discover its sysroot."
  :type '(choice (const :tag "Automatic discovery" nil) directory)
  :group 'gneiss)

;;; Syntax table & character-literal propertization

(eval-and-compile
  (defconst gneiss-mode--char-literal-regexp
    "#\\\\\\(?:u{[0-9a-fA-F]+}\\|space\\|newline\\|tab\\|return\\|.\\)"
    "Regexp matching Gneiss `#\\...' character literals."))

(defvar gneiss-mode-syntax-table
  (let ((table (make-syntax-table)))
    ;; Balanced delimiters
    (modify-syntax-entry ?\( "()" table)
    (modify-syntax-entry ?\) ")(" table)
    (modify-syntax-entry ?\[ "(]" table)
    (modify-syntax-entry ?\] ")[" table)
    ;; Reserved braces remain punctuation (used inside \u{HEX} escapes)
    (modify-syntax-entry ?\{ "." table)
    (modify-syntax-entry ?\} "." table)
    (modify-syntax-entry ?, "." table)

    ;; Line comments: ; to end of line
    (modify-syntax-entry ?\; "<" table)
    (modify-syntax-entry ?\n ">" table)

    ;; Strings and escapes
    (modify-syntax-entry ?\" "\"" table)
    (modify-syntax-entry ?\\ "\\" table)

    ;; Symbol constituents allowed in Gneiss LIdent / UIdent / qualified names
    (dolist (ch '(?- ?_ ?? ?! ?' ?/ ?< ?> ?= ?+ ?* ?~ ?$ ?& ?| ?^ ?% ?. ?: ?#))
      (modify-syntax-entry ch "_" table))

    table)
  "Syntax table for `gneiss-mode'.")

(defun gneiss-mode--syntax-propertize-function (start end)
  "Propertize character literals and multiline string fences from START to END.
Carry parser state between matches so scanning a region is linear.  Ordinary
quotes inside a generic string fence retain their literal string meaning."
  (goto-char start)
  (let ((parsed start)
        (state (save-excursion (parse-partial-sexp (point-min) start))))
    (while (re-search-forward
            (concat gneiss-mode--char-literal-regexp "\\|\"\"\"") end t)
      (let ((begin (match-beginning 0))
            (finish (match-end 0)))
        (setq state (save-excursion
                      (parse-partial-sexp parsed begin nil nil state))
              parsed begin)
        (cond
         ((eq (char-after begin) ?#)
          (unless (nth 8 state)
            (put-text-property begin finish 'syntax-table
                               (string-to-syntax "_"))))
         ((eq (nth 3 state) t)
          (when (save-excursion
                  (goto-char begin)
                  (skip-chars-backward " \t")
                  (bolp))
            (put-text-property begin (+ begin 2) 'syntax-table
                               (string-to-syntax "."))
            (put-text-property (+ begin 2) finish 'syntax-table
                               (string-to-syntax "|"))
            (put-text-property (nth 8 state) finish 'syntax-multiline t)))
         ((and (not (nth 8 state)) (not (nth 5 state))
               (looking-at "[ \t]*\r?\n"))
          (put-text-property begin (1+ begin) 'syntax-table
                             (string-to-syntax "|"))
          (put-text-property (1+ begin) finish 'syntax-table
                             (string-to-syntax "."))))))
    ;; Also extend reparsing back to an unfinished opening fence during edits.
    (setq state (parse-partial-sexp parsed end nil nil state))
    (when (eq (nth 3 state) t)
      (put-text-property (nth 8 state) end 'syntax-multiline t))))

;;; Font-lock

(defconst gneiss-mode--keywords
  '("module" "import" "as" "export"
    "define-type" "define-record"
    "decl" "define" "define-fn" "define-syntax" "syntax-rules"
    "fn" "let" "if" "match"
    "and" "or" "~>" "cond" "when" "unless" "let-ok" "let-some"
    "and*" "or*")
  "Reserved Gneiss keywords.")

(defconst gneiss-mode--lident-regexp
  "[a-z+*/<>=~$&|^%-][A-Za-z0-9_?!'/<>=+*~$&|^%-]*"
  "Regexp matching an unqualified Gneiss lowercase identifier.")

(defconst gneiss-mode--uident-regexp
  "[A-Z][A-Za-z0-9_?!-]*"
  "Regexp matching an unqualified Gneiss uppercase type/data constructor.")

(defconst gneiss-mode--modpath-regexp
  (concat gneiss-mode--lident-regexp "\\(?:\\." gneiss-mode--lident-regexp "\\)*")
  "Regexp matching a Gneiss module path.")

(defconst gneiss-mode--number-face
  (if (facep 'font-lock-number-face)
      'font-lock-number-face
    'font-lock-constant-face)
  "Face used for integer literals.")

(defconst gneiss-mode-font-lock-keywords
  (let ((kw-re (regexp-opt gneiss-mode--keywords 'symbols)))
    `(;; Character literals (before operators/identifiers)
      (,gneiss-mode--char-literal-regexp . font-lock-string-face)

      ;; Module & import paths
      (,(concat "(\\(module\\|import\\)\\_>[ \t]+\\(" gneiss-mode--modpath-regexp "\\)")
       (1 font-lock-keyword-face)
       (2 font-lock-constant-face))

      ;; Type & record declarations: (define-type Name ...) / (define-type (Name a) ...)
      (,(concat "(\\(define-type\\|define-record\\)\\_>[ \t]+(?\\(" gneiss-mode--uident-regexp "\\)\\_>")
       (1 font-lock-keyword-face)
       (2 font-lock-type-face))

      ;; Function definitions & declarations:
      ;; (define (name ...) ...), (define-fn name ...), (decl name : ...)
      (,(concat "(\\(define\\)\\_>[ \t]+(\\(" gneiss-mode--lident-regexp "\\)\\_>")
       (1 font-lock-keyword-face)
       (2 font-lock-function-name-face))
      (,(concat "(\\(define-fn\\|define-syntax\\|decl\\)\\_>[ \t]+\\(" gneiss-mode--lident-regexp "\\)\\_>")
       (1 font-lock-keyword-face)
       (2 font-lock-function-name-face))

      ;; Value definitions: (define [name : T] ...) / (define name ...)
      (,(concat "(\\(define\\)\\_>[ \t]+\\[\\(" gneiss-mode--lident-regexp "\\)\\_>")
       (1 font-lock-keyword-face)
       (2 font-lock-variable-name-face))
      (,(concat "(\\(define\\)\\_>[ \t]+\\(" gneiss-mode--lident-regexp "\\)\\_>")
       (1 font-lock-keyword-face)
       (2 font-lock-variable-name-face))

      ;; Syntactic delimiters are symbols, never runtime values.
      ("\\_<:[a-z][A-Za-z0-9_?!-]*\\_>" . font-lock-builtin-face)

      ;; Keywords
      (,kw-re . font-lock-keyword-face)

      ;; Booleans and wildcard
      ("\\_<\\(?:true\\|false\\|_\\)\\_>" . font-lock-constant-face)

      ;; Type annotation and arrow punctuation
      ("\\_<\\(?::\\|->\\)\\_>" . font-lock-builtin-face)

      ;; Integer literals (including optional leading minus and underscores)
      ("\\_<-[0-9][0-9_]*\\_>\\|\\_<[0-9][0-9_]*\\_>" . ',gneiss-mode--number-face)

      ;; Uppercase type & data constructors (bare or after module qualifier)
      (,(concat "\\(?:\\_<\\|\\.\\)\\(" gneiss-mode--uident-regexp "\\)\\_>")
       (1 font-lock-type-face))))
  "Font-lock rules for `gneiss-mode'.")

;;; Indentation

(defconst gneiss-mode--indent-specs
  '(("module"        . 1)
    ("import"        . 1)
    ("export"        . 1)
    ("decl"          . 1)
    ("define"        . 1)
    ("define-fn"     . 1)
    ("define-type"   . 1)
    ("define-record" . 1)
    ("define-syntax" . 1)
    ("syntax-rules"  . 1)
    ("cond"          . 0)
    ("when"          . 1)
    ("unless"        . 1)
    ("let-ok"        . 1)
    ("let-some"      . 1)
    ("and*"          . 0)
    ("or*"           . 0)
    ("fn"            . 1)
    ("let"           . 1)
    ("match"         . 1)
    ("if"            . 1))
  "Alist mapping Gneiss special-form head symbols to body indent counts.")

(defun gneiss-mode--indent-spec (head)
  "Return indentation rule for form HEAD string, or nil."
  (cdr (assoc head gneiss-mode--indent-specs)))

(defun gneiss-indent-function (indent-point state)
  "Indent Gneiss forms at INDENT-POINT given `parse-partial-sexp' STATE.
Inside `[...]', aligns items with the first element (or 1 column after `[`).
Inside `(...)', applies 2-space body indentation for Gneiss special forms and
standard Lisp argument alignment otherwise."
  (let ((containing-sexp (nth 1 state)))
    (goto-char containing-sexp)
    (cond
     ;; Bracketed forms: vectors, let bindings, match/define-fn clauses, params.
     ((eq (char-after containing-sexp) ?\[)
      (let ((bracket-col (current-column)))
        (forward-char 1)
        (skip-chars-forward " \t")
        (if (or (eolp) (looking-at ";"))
            (1+ bracket-col)
          (current-column))))
     ;; Parenthesized forms
     (t
      (let* ((open-col (current-column))
             (normal-indent (current-column))
             (head (save-excursion
                     (forward-char 1)
                     (when (looking-at "\\(?:\\sw\\|\\s_\\)+")
                       (match-string-no-properties 0))))
             (spec (and head (gneiss-mode--indent-spec head))))
        (if spec
            ;; Special form: count complete sexps before indent-point.
            (let ((count 0)
                  (first-arg-col nil))
              (forward-char 1)
              (condition-case nil
                  (progn
                    ;; Skip head
                    (forward-sexp 1)
                    (while (< (point) indent-point)
                      (skip-chars-forward " \t\n\r")
                      (while (looking-at ";")
                        (forward-line 1)
                        (skip-chars-forward " \t\n\r"))
                      (when (< (point) indent-point)
                        (unless first-arg-col
                          (setq first-arg-col (current-column)))
                        (forward-sexp 1)
                        (setq count (1+ count)))))
                (scan-error nil))
              (cond
               ;; Still on distinguished header argument(s)
               ((< count spec)
                (+ open-col (* 2 gneiss-indent-offset)))
               ;; Body / clauses / branches: uniform +gneiss-indent-offset
               (t
                (+ open-col gneiss-indent-offset))))
          ;; Ordinary function application / pipeline (~>):
          ;; Align with first argument if present on the opening line; else +offset.
          (forward-char 1)
          (let ((after-head
                 (condition-case nil
                     (progn
                       (forward-sexp 1)
                       (skip-chars-forward " \t")
                       (unless (or (eolp) (looking-at ";"))
                         (current-column)))
                   (scan-error nil))))
            (or after-head
                (+ normal-indent gneiss-indent-offset)))))))))

;;; Imenu

(defconst gneiss-mode-imenu-generic-expression
  `(("Functions"
     ,(concat "^[ \t]*(define[ \t]+(\\(" gneiss-mode--lident-regexp "\\)\\_>") 1)
    ("Functions"
     ,(concat "^[ \t]*(define-fn[ \t]+\\(" gneiss-mode--lident-regexp "\\)\\_>") 1)
    ("Values"
     ,(concat "^[ \t]*(define[ \t]+\\[?\\(" gneiss-mode--lident-regexp "\\)\\_>") 1)
    ("Declarations"
     ,(concat "^[ \t]*(decl[ \t]+\\(" gneiss-mode--lident-regexp "\\)\\_>") 1)
    ("Types"
     ,(concat "^[ \t]*(define-type[ \t]+(?\\(" gneiss-mode--uident-regexp "\\)\\_>") 1)
    ("Records"
     ,(concat "^[ \t]*(define-record[ \t]+(?\\(" gneiss-mode--uident-regexp "\\)\\_>") 1))
  "Imenu patterns for `gneiss-mode'.")

;;; Project & CLI integration

(defun gneiss-mode--project-root (&optional file)
  "Return the Gneiss project root directory for FILE or `default-directory'."
  (let ((dir (if file (file-name-directory file) default-directory)))
    (or (locate-dominating-file dir "gneiss-project.sexp")
        (locate-dominating-file dir "Cargo.toml")
        (locate-dominating-file dir "lib")
        (locate-dominating-file dir ".git")
        dir)))

(defun gneiss-mode--resolve-executable ()
  "Return the resolved `gneiss-executable' path, or signal a `user-error'."
  (let* ((exe (if (and (stringp gneiss-executable)
                       (not (string-empty-p gneiss-executable)))
                  gneiss-executable
                "gneiss"))
         (found (or (and (file-name-directory exe)
                         (file-executable-p exe)
                         exe)
                    (executable-find exe))))
    (unless found
      (user-error
       "Gneiss executable %S not found; add `gneiss' to PATH or set `gneiss-executable'"
       exe))
    found))

(defun gneiss-mode--command-prefix (_root)
  "Return shell command prefix to invoke the Gneiss CLI."
  (shell-quote-argument (gneiss-mode--resolve-executable)))

(defun gneiss-mode--source-directories (root)
  "Return existing source directories for ROOT in lookup order."
  (let ((stdlib (or gneiss-stdlib-dir
                    (and (not gneiss-sysroot-dir) (not (getenv "GNEISS_HOME"))
                         (getenv "GNEISS_LIB")))))
    (delete-dups
     (cl-loop for entry in (append gneiss-source-roots (and stdlib (list stdlib)))
              for path = (directory-file-name (expand-file-name entry root))
              when (file-directory-p path) collect path))))

(defun gneiss-mode--sysroot-args ()
  "Return explicit sysroot arguments, or nil for automatic discovery."
  (when-let* ((root (or gneiss-sysroot-dir (getenv "GNEISS_HOME"))))
    (list "--sysroot" (expand-file-name root))))

(defun gneiss-mode--root-args (root)
  "Build shell-quoted source root arguments for ROOT."
  (mapconcat (lambda (path) (concat "--root " (shell-quote-argument path)))
             (gneiss-mode--source-directories root) " "))

(defun gneiss-mode--run-cli (subcommand &optional extra-args)
  "Run Gneiss SUBCOMMAND on the current buffer's file with EXTRA-ARGS."
  (unless buffer-file-name
    (user-error "Buffer is not visiting a file"))
  (when (buffer-modified-p)
    (save-buffer))
  (let* ((file (expand-file-name buffer-file-name))
         (root (gneiss-mode--project-root file))
         (default-directory root)
         (prefix (gneiss-mode--command-prefix root))
         (roots (gneiss-mode--root-args root))
         (cmd (string-join
               (delq nil
                     (list prefix subcommand
                           (when-let* ((args (gneiss-mode--sysroot-args)))
                             (mapconcat #'shell-quote-argument args " "))
                           (unless (string-empty-p roots) roots)
                           (shell-quote-argument file)
                           extra-args))
               " ")))
    (compile cmd)))

;;;###autoload
(defun gneiss-check-file ()
  "Type-check and verify the current Gneiss file."
  (interactive)
  (gneiss-mode--run-cli "check"))

;;;###autoload
(defun gneiss-run-file (&optional args)
  "Run the current Gneiss file, optionally prompting for ARGS with prefix arg."
  (interactive
   (list (when current-prefix-arg
           (read-string "Program arguments: "))))
  (gneiss-mode--run-cli
   "run"
   (when (and args (not (string-empty-p args)))
     (concat "-- " args))))

;;;###autoload
(defun gneiss-format-buffer ()
  "Format in memory through a live session, or use `gneiss fmt --write'."
  (interactive)
  (unless (and (fboundp 'gneiss-live-format-buffer)
               (gneiss-live-format-buffer))
    (unless buffer-file-name
      (user-error "Buffer is not visiting a file"))
    (when (buffer-modified-p)
      (save-buffer))
    (let* ((file (expand-file-name buffer-file-name))
           (default-directory (gneiss-mode--project-root file))
           (args (append '("fmt") (gneiss-mode--sysroot-args)
                         (list "--write" file)))
           (out (get-buffer-create "*gneiss-fmt*")))
      (with-current-buffer out (erase-buffer))
      (if (eq 0 (apply #'call-process (gneiss-mode--resolve-executable)
                       nil out nil args))
          (revert-buffer t t t)
        (display-buffer out)
        (user-error "Gneiss formatter failed; see *gneiss-fmt*")))))

(autoload 'gneiss-switch-to-repl "gneiss-repl" nil t)
(autoload 'gneiss-jack-in "gneiss-repl" nil t)
(autoload 'gneiss-live-load-module "gneiss-repl" nil t)

(defun gneiss-mode-load-module-or-jack-in ()
  "Load this module, offering to start its project's REPL when needed."
  (interactive)
  (if (bound-and-true-p gneiss-live-mode)
      (call-interactively #'gneiss-live-load-module)
    (let ((root (gneiss-mode--project-root buffer-file-name))
          (source (current-buffer)))
      (when (y-or-n-p (format "No live Gneiss REPL for project %s. Jack in now? " root))
        (gneiss-jack-in root)
        ;; Jack-in displays the REPL; publication must use the source buffer.
        (with-current-buffer source
          (call-interactively #'gneiss-live-load-module))))))

;;; Keymap & major mode definition

(defvar gneiss-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "C-c C-c") #'gneiss-check-file)
    (define-key map (kbd "C-c C-z") #'gneiss-switch-to-repl)
    (define-key map (kbd "C-c C-r") #'gneiss-run-file)
    (define-key map (kbd "C-c C-k") #'gneiss-mode-load-module-or-jack-in)
    (define-key map (kbd "C-c C-f") #'gneiss-format-buffer)
    map)
  "Keymap for `gneiss-mode'.")

;;;###autoload
(define-derived-mode gneiss-mode prog-mode "Gneiss"
  "Major mode for editing Gneiss code.

\\{gneiss-mode-map}"
  :syntax-table gneiss-mode-syntax-table
  :group 'gneiss

  ;; Comments
  (setq-local comment-start "; ")
  (setq-local comment-end "")
  (setq-local comment-start-skip ";+[ \t]*")
  (setq-local comment-add 0)

  ;; Syntax propertization & font-lock
  (setq-local syntax-propertize-function #'gneiss-mode--syntax-propertize-function)
  (add-hook 'syntax-propertize-extend-region-functions
            #'syntax-propertize-multiline nil t)
  (add-hook 'syntax-propertize-extend-region-functions
            #'syntax-propertize-wholelines nil t)
  (setq-local font-lock-defaults '(gneiss-mode-font-lock-keywords))

  ;; Indentation (2-space Lisp/Gneiss rules)
  (setq-local indent-tabs-mode nil)
  (setq-local tab-width gneiss-indent-offset)
  (setq-local indent-line-function #'lisp-indent-line)
  (setq-local lisp-indent-function #'gneiss-indent-function)

  ;; S-exp & defun navigation
  (setq-local parse-sexp-ignore-comments t)
  (setq-local open-paren-in-column-0-is-defun-start t)

  ;; Imenu
  (setq-local imenu-generic-expression gneiss-mode-imenu-generic-expression)

  ;; Electric indent on closing delimiters
  (setq-local electric-indent-chars
              (append '(?\) ?\]) electric-indent-chars)))

;;;###autoload
(add-to-list 'auto-mode-alist '("\\.gneiss\\'" . gneiss-mode))

(provide 'gneiss-mode)
;;; gneiss-mode.el ends here
