/**
 * Provide the MSFragger.class launcher entry required by FragPipe 22's JAR check.
 * Native scoring classes remain in the original engine JAR.
 */
public final class MSFragger {
    private MSFragger() {}

    public static void main(String[] args) throws Throwable {
        IntactPeptideMSFragger.main(args);
    }
}
