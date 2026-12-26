from pathlib import Path
import subprocess,hashlib,time
R=Path(__file__).resolve().parent
ROOT=R.parent
def guard():
    cmd="""$ErrorActionPreference='Stop';$null=Get-WinEvent -LogName System -MaxEvents 1; $v=Get-WinEvent -FilterHashtable @{LogName='System';StartTime=[datetime]'2026-12-22T22:59:55';Level=1,2,3} -ErrorAction SilentlyContinue | Where-Object {$_.ProviderName -match '^(disk|stornvme|storahci|Ntfs|Microsoft-Windows-Ntfs|Microsoft-Windows-WHEA-Logger|volmgr|partmgr|iaStor.*)$'};if($v){$v|Select-Object -First 3 TimeCreated,ProviderName,Id;exit 8};exit 0"""
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',cmd],check=True)
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
if __name__=='__main__':guard();print('storage log clean')

