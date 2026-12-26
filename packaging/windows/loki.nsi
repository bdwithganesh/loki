; Loki NSIS installer script (NSIS 3.x, Unicode, per-machine x64).
;
; Normal use (from the repository root; build-windows.ps1 -Nsis does this for you):
;   makensis /V2 /DVERSION=0.1.0 /DVERSION4=0.1.0.0 ^
;     /DSTAGING_DIR=C:\abs\staging /DOUTFILE=C:\abs\dist\loki-0.1.0-x64-setup.exe ^
;     /DPROJECT_URL=https://github.com/bdwithganesh/loki /DMANUFACTURER="Loki Contributors" ^
;     /DESTIMATED_SIZE_KB=18000 packaging\windows\loki.nsi
;
; STAGING_DIR must contain loki.exe, README.md, LICENSE and docs\PACKAGING.md.
;
; PATH handling:
;   * If the EnVar plugin (third-party, not bundled with stock NSIS) is present in
;     ${NSISDIR}\Plugins\x86-unicode\EnVar.dll, it is compiled in and updates the machine
;     PATH in the registry (deduplicated, REG_EXPAND_SZ preserved) and removes the entry on
;     uninstall.
;   * Otherwise a fallback uses the built-in nsExec plugin to call Windows PowerShell
;     ([Environment]::SetEnvironmentVariable with 'Machine' scope). It has no 1024-character
;     PATH limit and leaves the existing entries in order, but .NET may rewrite the PATH value
;     as a plain string. Either way the change is broadcast with WM_SETTINGCHANGE.
;
; NOTE: this script has not been compiled in the scaffolding environment (makensis is not
; installed there); see docs/PACKAGING.md for verification status.

Unicode true

!ifndef VERSION
  !define VERSION "0.1.0"
!endif
!ifndef VERSION4
  !define VERSION4 "${VERSION}.0"
!endif
!ifndef STAGING_DIR
  !define STAGING_DIR "target\package-staging\windows\loki-${VERSION}-x64"
!endif
!ifndef OUTFILE
  !define OUTFILE "dist\loki-${VERSION}-x64-setup.exe"
!endif
!ifndef PROJECT_URL
  !define PROJECT_URL "https://github.com/bdwithganesh/loki"
!endif
!ifndef MANUFACTURER
  !define MANUFACTURER "Loki Contributors"
!endif
!ifndef ESTIMATED_SIZE_KB
  !define ESTIMATED_SIZE_KB 18000
!endif
!ifndef ICON_FILE
  !define ICON_FILE "${STAGING_DIR}\loki.ico"
!endif

!define MUI_ICON "${ICON_FILE}"
!define MUI_UNICON "${ICON_FILE}"

!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"
!include "WinMessages.nsh"

!if /FileExists "${NSISDIR}\Plugins\x86-unicode\EnVar.dll"
  !define LOKI_HAVE_ENVAR
!endif

Name "Loki ${VERSION}"
Caption "Installing Loki ${VERSION}"
BrandingText "Loki ${VERSION}"
OutFile "${OUTFILE}"
InstallDir "$PROGRAMFILES64\Loki"
InstallDirRegKey HKLM "Software\Loki" "InstallDir"
RequestExecutionLevel admin
SetCompressor /SOLID lzma
ShowInstDetails show
ShowUninstDetails show

VIProductVersion "${VERSION4}"
VIAddVersionKey /LANG=1033 "ProductName" "Loki"
VIAddVersionKey /LANG=1033 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "FileVersion" "${VERSION4}"
VIAddVersionKey /LANG=1033 "FileDescription" "Loki ${VERSION} installer"
VIAddVersionKey /LANG=1033 "CompanyName" "${MANUFACTURER}"
VIAddVersionKey /LANG=1033 "LegalCopyright" "Loki Contributors. MIT license."

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

; ---------------------------------------------------------------------------
; Machine PATH helpers (HKLM environment, used by both installer and uninstaller)
; ---------------------------------------------------------------------------

!macro LokiAddToPath
  DetailPrint "Adding $INSTDIR to the system PATH..."
  !ifdef LOKI_HAVE_ENVAR
    EnVar::SetHKLM
    EnVar::AddValue "PATH" "$INSTDIR"
    Pop $0
    ${If} $0 != 0
      DetailPrint "Warning: EnVar::AddValue returned error code $0; add $INSTDIR to PATH manually."
    ${EndIf}
  !else
    nsExec::Exec `powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "$$ErrorActionPreference='Stop'; $$dir='$INSTDIR'; $$p=[Environment]::GetEnvironmentVariable('Path','Machine'); $$parts=@(); if ($$p) { $$parts=@($$p -split ';' | Where-Object { $$_ -ne '' }) }; if ($$parts -notcontains $$dir) { [Environment]::SetEnvironmentVariable('Path', ((@($$parts) + $$dir) -join ';'), 'Machine') }"`
    Pop $0
    ${If} $0 != 0
      DetailPrint "Warning: could not update the system PATH automatically (exit code $0). Add $INSTDIR to PATH manually."
    ${EndIf}
  !endif
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=2000
!macroend

!macro LokiRemoveFromPath
  DetailPrint "Removing $INSTDIR from the system PATH..."
  !ifdef LOKI_HAVE_ENVAR
    EnVar::SetHKLM
    EnVar::DeleteValue "PATH" "$INSTDIR"
    Pop $0
    ; 0 = success, 5 = the value was not present (nothing to remove).
    ${If} $0 != 0
      ${AndIf} $0 != 5
      DetailPrint "Warning: EnVar::DeleteValue returned error code $0; remove $INSTDIR from PATH manually."
    ${EndIf}
  !else
    nsExec::Exec `powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command "$$ErrorActionPreference='Stop'; $$dir='$INSTDIR'; $$p=[Environment]::GetEnvironmentVariable('Path','Machine'); if ($$p) { $$parts=@($$p -split ';' | Where-Object { $$_ -ne '' -and $$_ -ne $$dir }); [Environment]::SetEnvironmentVariable('Path', ($$parts -join ';'), 'Machine') }"`
    Pop $0
    ${If} $0 != 0
      DetailPrint "Warning: could not update the system PATH automatically (exit code $0). Remove $INSTDIR from PATH manually."
    ${EndIf}
  !endif
  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=2000
!macroend

; ---------------------------------------------------------------------------
; Installer
; ---------------------------------------------------------------------------

Function .onInit
  ${IfNot} ${RunningX64}
    MessageBox MB_OK|MB_ICONSTOP "Loki requires 64-bit Windows (x64)."
    Abort
  ${EndIf}
FunctionEnd

Section "Loki (required)" SecMain
  SectionIn RO

  SetOutPath "$INSTDIR"
  SetOverwrite on
  File "${STAGING_DIR}\loki.exe"
  File "${STAGING_DIR}\loki.ico"
  File "${STAGING_DIR}\README.md"
  File "${STAGING_DIR}\LICENSE"
  SetOutPath "$INSTDIR\docs"
  File "${STAGING_DIR}\docs\PACKAGING.md"
  SetOutPath "$INSTDIR"

  WriteUninstaller "$INSTDIR\uninstall.exe"

  CreateDirectory "$SMPROGRAMS\Loki"
  CreateShortCut "$SMPROGRAMS\Loki\Loki.lnk" "$INSTDIR\loki.exe" "" "$INSTDIR\loki.ico" 0

  WriteRegStr HKLM "Software\Loki" "InstallDir" "$INSTDIR"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "DisplayName" "Loki ${VERSION}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "DisplayVersion" "${VERSION}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "Publisher" "${MANUFACTURER}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "URLInfoAbout" "${PROJECT_URL}"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "DisplayIcon" "$INSTDIR\loki.ico"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "QuietUninstallString" '"$INSTDIR\uninstall.exe" /S'
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "NoModify" 1
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "NoRepair" 1
  WriteRegDWORD HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki" "EstimatedSize" ${ESTIMATED_SIZE_KB}

  !insertmacro LokiAddToPath
SectionEnd

; ---------------------------------------------------------------------------
; Uninstaller
; ---------------------------------------------------------------------------

Function un.onInit
  ReadRegStr $INSTDIR HKLM "Software\Loki" "InstallDir"
  ${If} $INSTDIR == ""
    StrCpy $INSTDIR "$PROGRAMFILES64\Loki"
  ${EndIf}
FunctionEnd

Section "Uninstall"
  !insertmacro LokiRemoveFromPath

  Delete "$SMPROGRAMS\Loki\Loki.lnk"
  RMDir "$SMPROGRAMS\Loki"

  Delete "$INSTDIR\loki.exe"
  Delete "$INSTDIR\loki.ico"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\docs\PACKAGING.md"
  RMDir "$INSTDIR\docs"
  Delete "$INSTDIR\uninstall.exe"
  RMDir "$INSTDIR"

  DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\Loki"
  DeleteRegKey HKLM "Software\Loki"
SectionEnd
