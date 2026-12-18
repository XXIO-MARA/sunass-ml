$ErrorActionPreference = "Stop"
$env:JAVA_HOME = "C:\Program Files\Java\jdk-21.0.10"
Set-Location "$PSScriptRoot\java-web"
& "C:\Program Files\netbeans\java\maven\bin\mvn.cmd" spring-boot:run
