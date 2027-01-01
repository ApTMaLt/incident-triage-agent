# Title: RabbitMQ ACCESS_REFUSED Remote Guest Login Blocked

## Symptoms
- `ACCESS_REFUSED - Login was refused using authentication mechanism PLAIN`
- Cannot log in to RabbitMQ management UI (`:15672`) or AMQP port (`:5672`) from a remote host using `guest/guest`.

## Root Cause
Since RabbitMQ 3.3.0, the default `guest` account is restricted to `localhost` (`loopback_users`) for security. Remote clients and management logins must use a dedicated user with explicit permissions.

## Remediation
1. Check existing users and vhost permissions:
   ```bash
   rabbitmqctl list_users
   rabbitmqctl list_permissions -p /
   ```
2. Create a dedicated service or administrator account (do not disable `loopback_users` for `guest` in production):
   ```bash
   rabbitmqctl add_user <username> <strong_password>
   rabbitmqctl set_user_tags <username> administrator
   rabbitmqctl set_permissions -p / <username> ".*" ".*" ".*"
   ```
3. Update client credentials to use the new account.

## Source
- Reviewed from StackOverflow #22850546 (score: 231/590): https://stackoverflow.com/questions/22850546

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "auth",
  "http_code": null,
  "log_template": "rabbitmq access_refused remote guest login blocked",
  "service": "rabbitmq"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/etc/rabbitmq/rabbitmq.conf"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "rabbitmq"
}
```
