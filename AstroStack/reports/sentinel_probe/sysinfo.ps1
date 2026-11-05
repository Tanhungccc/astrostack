$cs = Get-CimInstance Win32_ComputerSystem
$cpu = Get-CimInstance Win32_Processor
$os = Get-CimInstance Win32_OperatingSystem
$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'NVIDIA' }
[math]::Round($cs.TotalPhysicalMemory/1GB,1)
$cpu.Name
"cores=$($cpu.NumberOfCores) logical=$($cpu.NumberOfLogicalProcessors)"
$totGB = [math]::Round($os.TotalVisibleMemorySize/1MB,1)
$freeGB = [math]::Round($os.FreePhysicalMemory/1MB,1)
$usedPct = [math]::Round(($os.TotalVisibleMemorySize-$os.FreePhysicalMemory)/$os.TotalVisibleMemorySize*100,1)
"RAM total=${totGB}GB free=${freeGB}GB used=${usedPct}%"
if ($gpu) { "GPU: $($gpu.Name) driver=$($gpu.DriverVersion)" }
$load = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
"CPU load now: ${load}%"
