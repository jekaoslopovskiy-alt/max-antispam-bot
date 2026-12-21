Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")
rootDir = fso.GetParentFolderName(WScript.ScriptFullName)
sh.CurrentDirectory = rootDir
cmd = "cmd.exe /c " & Chr(34) & Chr(34) & rootDir & "\start_bot.bat" & Chr(34) & " --autostart" & Chr(34)
rc = sh.Run(cmd, 0, True)
WScript.Quit rc
