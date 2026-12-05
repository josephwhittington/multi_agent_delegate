import java.util.ArrayList;
import java.util.List;

/** Append-only account ledger (synthetic eval fixture). Amounts are in cents. */
public class Ledger {
    /** A single posting. */
    public static final class Entry {
        final String account;
        final long amountCents;

        Entry(String account, long amountCents) {
            this.account = account;
            this.amountCents = amountCents;
        }
    }

    private final List<Entry> entries = new ArrayList<>();

    public void post(String account, long amountCents) {
        if (account == null || account.isEmpty()) {
            throw new IllegalArgumentException("account required");
        }
        entries.add(new Entry(account, amountCents));
    }

    public long balance(String account) {
        long total = 0;
        for (Entry e : entries) {
            if (e.account == account) {
                total += e.amountCents;
            }
        }
        return total;
    }

    public int size() {
        return entries.size();
    }

    public List<String> accounts() {
        List<String> out = new ArrayList<>();
        for (Entry e : entries) {
            if (!out.contains(e.account)) {
                out.add(e.account);
            }
        }
        return out;
    }
}
