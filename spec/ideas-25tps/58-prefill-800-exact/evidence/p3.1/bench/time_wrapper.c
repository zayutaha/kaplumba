#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static volatile sig_atomic_t requested_signal = 0;
static void record_signal(int signal_number) { requested_signal = signal_number; }

int main(int argc, char **argv) {
  const char *time_path = "/usr/bin/time";
  const char *splash_path = "/Users/zayaantaha/.kaplumba/dev/wt-800-p3a/build-p3a/splash";
  char **command = calloc((size_t)argc + 3, sizeof(*command));
  if (!command) return 125;
  command[0] = (char *)time_path;
  command[1] = "-l";
  command[2] = (char *)splash_path;
  for (int i = 1; i < argc; ++i) command[i + 2] = argv[i];
  command[argc + 2] = NULL;

  struct sigaction action = {0};
  action.sa_handler = record_signal;
  sigemptyset(&action.sa_mask);
  if (sigaction(SIGTERM, &action, NULL) || sigaction(SIGINT, &action, NULL)) return 125;

  pid_t child = fork();
  if (child < 0) return 125;
  if (child == 0) {
    struct sigaction defaults = {0};
    defaults.sa_handler = SIG_DFL;
    sigemptyset(&defaults.sa_mask);
    sigaction(SIGTERM, &defaults, NULL);
    sigaction(SIGINT, &defaults, NULL);
    execv(time_path, command);
    perror("execv /usr/bin/time");
    _exit(127);
  }

  int status = 0;
  while (waitpid(child, &status, 0) < 0) {
    if (errno == EINTR) continue;
    return 125;
  }
  (void)requested_signal;
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
  return 125;
}
