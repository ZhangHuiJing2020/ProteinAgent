# 局域网与公网访问

网页和 FastAPI 使用同一个域名/端口，前端所有 API 请求均为 `/api/...` 相对地址。因此访问其他主机时不需要修改前端，也不需要开放跨域。现有服务默认仅本机访问；下面的命令才会开启网络监听。

## 方案一：局域网演示（最快）

电脑与演示设备连接同一可信局域网。在项目根目录运行：

```powershell
# 如果已经在8000端口运行服务，先在原终端 Ctrl+C 停止它。
.\start.ps1 -Lan
# 也可指定端口：
.\start.ps1 -Lan -Port 8001
# 等价 Python 命令（数据与模型已准备好时）：
.\.venv\Scripts\python.exe -m evolvelab.cli serve --host 0.0.0.0 --port 8000
```

用 `ipconfig` 查看当前连接的 Wi-Fi/以太网 IPv4 地址。例如本机为 `192.168.1.25`，其他设备访问 `http://192.168.1.25:8000`。这个IP只是示例，必须换成你的实际地址；`0.0.0.0` 是监听地址，不能直接作为访问网址。电脑需保持开机、服务运行。

若打不开，先确认本机 `http://127.0.0.1:8000/api/health` 正常，再检查 Windows 防火墙与网络隔离。需要允许入站时，仅针对可信“专用”网络和本地子网开放该端口；不要关闭防火墙。在你决定开放后，可在管理员 PowerShell 执行：

```powershell
New-NetFirewallRule -DisplayName "EvolveLab LAN 8000" -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8000 -Profile Private -RemoteAddress LocalSubnet
# 演示结束后撤销这一条规则：
Remove-NetFirewallRule -DisplayName "EvolveLab LAN 8000"
```

这里没有自动修改系统防火墙。访客Wi-Fi、校园网隔离、VPN和不同网段可能阻断互访；防火墙规则本身不能解决这些限制。

可选密码登录（在同一启动终端设置）：

```powershell
$env:EVOLVE_USERNAME="researcher"
$env:EVOLVE_PASSWORD="换成你自己的强密码"
.\start.ps1 -Lan
```

浏览器会弹出登录框，网页、API、文档和下载都需登录；`/api/health` 为探活保留。HTTP不加密传输密码，仅用于可信内网；涉及不可信网络时使用下面的HTTPS方案或有访问控制的私有网络。Basic登录由浏览器缓存，结束共享后关闭对应浏览器会话或更换服务端密码。

## 方案二：公网演示（推荐云服务器 + 域名 + HTTPS）

需要一台可安装 Docker Compose 的 Linux 云服务器，建议至少2核/2GB内存，以及指向该服务器公网IP的域名。此项目已提供 `Dockerfile`、`compose.yaml`、`deploy/Caddyfile`；本次未创建云资源、修改DNS、开放防火墙或实际部署公网。

1. 将项目代码和现有 `outputs/` 结果目录上传到服务器。报告PDF也包含在现有结果里。
2. 域名 A 记录指向服务器公网IPv4；若设置AAAA，也要保证IPv6路由可达。为证书签发和网站访问允许TCP 80/443。应用8000端口不映射到公网。
3. 复制 `.env.example` 为本地 `.env`，至少填写：

```dotenv
EVOLVE_DOMAIN=你的真实域名
EVOLVE_USERNAME=researcher
EVOLVE_PASSWORD=设置你自己的随机强密码
```

4. 在项目根目录执行：

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose logs --tail=100 app caddy
```

Caddy使用真实域名自动申请证书，访问 `https://你的真实域名` 后输入账号密码即可。`.env` 由Compose读取；Python直接启动仍只读取shell环境变量。不要把 `.env` 或密钥提交到GitHub。不要将含已展开密码的 `docker compose config` 输出分享出去，校验使用 `--quiet`。

构建时安装服务依赖，从固定且校验哈希的数据源下载公开数据，再生成处理分区和RF模型，因此构建需要网络。镜像不安装PDF生成依赖，直接提供已附PDF下载。容器使用非root用户；应用单进程、每次最多一个迭代实验，任务只驻留内存。更新后运行 `docker compose up -d --build`；停止用 `docker compose down`（默认保留证书卷）。

公网配置强制要求非空密码；未设置时Compose或服务启动会失败。默认关闭LLM，以免访问者触发外部API费用。若未来启用LLM，密钥只能放在服务端，同时应进一步限制访客调用权限。

此配置适合少量评审共享的带密码演示。若需匿名公开、较多并发或长期托管，应另外增加只读访客/管理员权限、调用限额、持久化任务队列和监控。当前不是多用户生产平台；不要启用多个Uvicorn worker，否则内存任务状态无法共享。

## 如何选择

| 使用场景 | 方案 |
|---|---|
| 同办公室/同Wi-Fi答辩 | `start.ps1 -Lan` |
| 异地评审、稳定网址 | 云服务器 + Docker Compose + Caddy |
| 临时外网转发 | 可接已有隧道服务，但须启用密码，并由你选择服务后配置 |

Docker在本机未安装，容器构建和公网证书签发尚未实测；密码、同源限制和接口兼容已通过本地集成测试。正式发布前应在目标服务器跑通构建、登录、推荐与实验回放。
