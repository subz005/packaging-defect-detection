import os
import socket
from app.flask_app import app


def get_lan_ips():
    """Return usable LAN IP addresses for opening the Flask app on another device."""
    ips = set()

    # Method 1: route-based LAN IP detection. This does not need real internet traffic.
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass

    # Method 2: hostname-based detection as fallback.
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass

    # Filter out loopback/link-local addresses and sort common private networks first.
    filtered = []
    for ip in ips:
        if not ip or ip.startswith("127.") or ip.startswith("169.254."):
            continue
        filtered.append(ip)

    def priority(ip):
        if ip.startswith("192.168."):
            return (0, ip)
        if ip.startswith("10."):
            return (1, ip)
        if ip.startswith("172."):
            return (2, ip)
        return (3, ip)

    return sorted(set(filtered), key=priority)


if __name__ == "__main__":
    port = int(os.getenv("QC_PORT", "5000"))
    host = os.getenv("QC_HOST", "0.0.0.0")
    debug = os.getenv("QC_DEBUG", "0").lower() in {"1", "true", "yes"}
    use_https = os.getenv("QC_USE_HTTPS", "0").lower() in {"1", "true", "yes"}
    ssl_context = "adhoc" if use_https else None
    protocol = "https" if use_https else "http"
    lan_ips = get_lan_ips()

    print("\n" + "=" * 68)
    print("Packaging QC server starting...")
    print(f"Laptop / same PC address: {protocol}://127.0.0.1:{port}")
    if lan_ips:
        print("Mobile / other device address:")
        for ip in lan_ips:
            print(f"  Dashboard: {protocol}://{ip}:{port}")
            print(f"  Inspection: {protocol}://{ip}:{port}/inspection")
            print(f"  Advanced QC: {protocol}://{ip}:{port}/advanced")
    else:
        print("Mobile / other device address: Could not auto-detect LAN IP.")
        print("Run ipconfig in PowerShell and use your IPv4 Address like:")
        print(f"  {protocol}://YOUR-IPV4-ADDRESS:{port}")
    print("\nImportant for mobile access:")
    print("  1) Laptop and mobile must be connected to the same Wi-Fi / hotspot.")
    print("  2) Allow Python/Flask through Windows Firewall if prompted.")
    print("  3) Keep this PowerShell window open while using the app on mobile.")
    print("  4) IMPORTANT: This normal server is HTTP. Do NOT type https:// before the LAN IP.")
    print("  5) For live Android/iPhone preview, stop this server and run RUN_UNIFIED_HTTPS_WINDOWS.bat.")
    print("  6) On normal HTTP mobile access, Use Camera opens the native phone camera fallback.")
    print("=" * 68 + "\n")

    app.run(host=host, port=port, debug=debug, use_reloader=False, threaded=True, ssl_context=ssl_context)
